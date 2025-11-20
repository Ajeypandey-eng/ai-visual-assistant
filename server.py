
import base64
import cv2
import numpy as np
import time
import asyncio
import json
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse

# Import our existing modules
# We wrap imports in try-except to handle missing dependencies gracefully, 
# though for this server they are required.
try:
    from object_detection import init_yolo, detect_objects
    from ocr_reader import init_ocr, run_ocr
    from captioning import init_blip, generate_caption
    from depth_estimator import init_midas, estimate_depth
    from utils import prioritize_and_format
except ImportError as e:
    print(f"Error importing modules: {e}")

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# Global State for Models
models = {
    "yolo": None,
    "yolo_names": {},
    "ocr": None,
    "blip_processor": None,
    "blip_model": None,
    "midas_model": None,
    "midas_transform": None
}

# Config (can be adjusted via WebSocket messages if we implement settings)
CONFIG = {
    "enable_ocr": True,
    "enable_caption": False, # Default off for performance
    "enable_depth": False,   # Default off for performance
    "conf_threshold": 0.35,
    "ocr_interval": 2.0,
    "caption_interval": 5.0,
    "depth_interval": 2.0,
    "object_interval": 1.0
}

# State timers per connection (simplified for single user focus, but good to keep separate)
class ClientState:
    def __init__(self):
        self.last_ocr = 0.0
        self.last_caption = 0.0
        self.last_depth = 0.0
        self.last_obj_state = {'t': 0.0}

@app.on_event("startup")
async def startup_event():
    print("Loading models...")
    # Initialize YOLO
    models["yolo"], models["yolo_names"] = init_yolo("yolov8n.pt")
    
    # Initialize OCR
    if CONFIG["enable_ocr"]:
        try:
            models["ocr"] = init_ocr(['en'], gpu=False)
        except Exception as e:
            print(f"OCR init failed: {e}")

    # Initialize Caption (Lazy load if enabled, or load now)
    # For now, we load if enabled in config, or we can load on demand.
    # Let's load on demand or if enabled.
    
    print("Models loaded.")

@app.get("/", response_class=HTMLResponse)
async def get(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    state = ClientState()
    
    try:
        while True:
            data = await websocket.receive_text()
            # Expecting JSON with "image" (base64) and optional "config" updates
            try:
                message = json.loads(data)
            except json.JSONDecodeError:
                continue
                
            if "config" in message:
                # Update config
                for k, v in message["config"].items():
                    if k in CONFIG:
                        CONFIG[k] = v
                        # Handle dynamic model loading if needed
                        if k == "enable_caption" and v and models["blip_model"] is None:
                            print("Loading BLIP...")
                            models["blip_processor"], models["blip_model"] = init_blip()
                        if k == "enable_depth" and v and models["midas_model"] is None:
                            print("Loading MiDaS...")
                            models["midas_model"], models["midas_transform"] = init_midas()
                continue

            if "image" not in message:
                continue

            # Decode image
            img_data = base64.b64decode(message["image"].split(',')[1])
            nparr = np.frombuffer(img_data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if frame is None:
                continue

            now = time.time()
            results = {
                "objects": [],
                "ocr": [],
                "caption": None,
                "depth_warning": False,
                "speech": None
            }

            # 1. YOLO
            if models["yolo"]:
                objects = detect_objects(frame, models["yolo"], models["yolo_names"], conf_threshold=CONFIG["conf_threshold"])
                # Format for frontend: [[label, conf, [x1, y1, x2, y2]], ...]
                # detect_objects returns list of (label, conf, bbox)
                # bbox is [x1, y1, x2, y2]
                results["objects"] = objects
            else:
                objects = []

            # 2. OCR
            ocr_texts = []
            if CONFIG["enable_ocr"] and models["ocr"] and (now - state.last_ocr >= CONFIG["ocr_interval"]):
                ocr_texts = run_ocr(frame, models["ocr"])
                state.last_ocr = now
                results["ocr"] = [t[0] for t in ocr_texts] # Just send text strings

            # 3. Depth
            depth_val = None
            if CONFIG["enable_depth"] and models["midas_model"] and (now - state.last_depth >= CONFIG["depth_interval"]):
                depth_val = estimate_depth(frame, models["midas_model"], models["midas_transform"])
                state.last_depth = now
                if depth_val is not None and depth_val < 0.22: # Threshold from utils
                    results["depth_warning"] = True

            # 4. Caption
            caption = None
            if CONFIG["enable_caption"] and models["blip_model"] and (now - state.last_caption >= CONFIG["caption_interval"]):
                caption = generate_caption(frame, models["blip_processor"], models["blip_model"])
                state.last_caption = now
                results["caption"] = caption

            # 5. Prioritize & Format Message
            msg, _ = prioritize_and_format(
                objects, 
                ocr_texts, 
                caption, 
                depth_val, 
                object_announce_interval=CONFIG["object_interval"],
                last_object_time_holder=state.last_obj_state
            )
            
            if msg:
                results["speech"] = msg

            await websocket.send_json(results)

    except WebSocketDisconnect:
        print("Client disconnected")
    except Exception as e:
        print(f"Error in websocket loop: {e}")
        await websocket.close()
