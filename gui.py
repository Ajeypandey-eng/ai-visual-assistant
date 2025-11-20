"""
gui.py
Tkinter GUI frontend for AI-Visual-Assistant.

Features:
 - Start / Stop capture
 - Toggle OCR, Captioning, Depth
 - Lightweight mode (disables heavy models)
 - Frame skip setting (process every Nth frame)
 - Interval controls for OCR / Caption / Depth
 - Simple log/status area
 - Video preview (resized)
 - Uses your existing modules (object_detection, ocr_reader, captioning, depth_estimator, utils)

Run:
    source aiassist/bin/activate   # or activate venv on Windows
    python gui.py
"""

import threading
import time
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import cv2
from PIL import Image, ImageTk

# Attempt to import your modules; fall back gracefully if not present
try:
    from object_detection import init_yolo, detect_objects
except Exception as e:
    init_yolo, detect_objects = None, None
try:
    from ocr_reader import init_ocr, run_ocr
except Exception:
    init_ocr, run_ocr = None, None
try:
    from captioning import init_blip, generate_caption
except Exception:
    init_blip, generate_caption = None, None
try:
    from depth_estimator import init_midas, estimate_depth
except Exception:
    init_midas, estimate_depth = None, None
try:
    from utils import init_tts, speak_async, prioritize_and_format, draw_overlay
except Exception:
    init_tts, speak_async, prioritize_and_format, draw_overlay = None, None, None, None

# Default config
DEFAULT_MODEL = "yolov8n.pt"
DEFAULT_CONF = 0.35
DEFAULT_FRAME_SKIP = 3  # process every 3rd frame by default
DEFAULT_OCR_INTERVAL = 2.0
DEFAULT_CAPTION_INTERVAL = 6.0
DEFAULT_DEPTH_INTERVAL = 2.0
SPEAK_MIN_INTERVAL = 1.2

class App:
    def __init__(self, root):
        self.root = root
        root.title("AI Visual Assistant - GUI")
        self.running = False
        self.capture_thread = None
        self.stop_event = threading.Event()
        self.cap = None

        # Models / resources
        self.yolo_model = None
        self.yolo_names = {}
        self.ocr_reader = None
        self.blip_processor = None
        self.blip_model = None
        self.midas_model = None
        self.midas_transform = None
        self.tts = None

        # State
        self.last_ocr_time = 0.0
        self.last_caption_time = 0.0
        self.last_depth_time = 0.0
        self.last_speak = 0.0
        self.last_obj_time = {'t': 0.0}
        self.recent_texts = []

        # UI variables
        self.var_enable_ocr = tk.BooleanVar(value=True)
        self.var_enable_caption = tk.BooleanVar(value=False)  # off by default for slow CPU
        self.var_enable_depth = tk.BooleanVar(value=False)
        self.var_lightweight = tk.BooleanVar(value=False)

        self.var_frame_skip = tk.IntVar(value=DEFAULT_FRAME_SKIP)
        self.var_ocr_interval = tk.DoubleVar(value=DEFAULT_OCR_INTERVAL)
        self.var_caption_interval = tk.DoubleVar(value=DEFAULT_CAPTION_INTERVAL)
        self.var_depth_interval = tk.DoubleVar(value=DEFAULT_DEPTH_INTERVAL)
        self.var_conf_threshold = tk.DoubleVar(value=DEFAULT_CONF)

        self._build_ui()

    def _build_ui(self):
        root = self.root

        # Left: video panel
        video_frame = ttk.LabelFrame(root, text="Camera")
        video_frame.grid(row=0, column=0, padx=6, pady=6, sticky="nsew")
        self.video_label = ttk.Label(video_frame)
        self.video_label.grid(row=0, column=0)

        # Right: controls
        ctrl_frame = ttk.LabelFrame(root, text="Controls")
        ctrl_frame.grid(row=0, column=1, padx=6, pady=6, sticky="ns")

        # Start / Stop buttons
        self.btn_start = ttk.Button(ctrl_frame, text="Start", command=self.start)
        self.btn_start.grid(row=0, column=0, padx=4, pady=4, sticky="ew")
        self.btn_stop = ttk.Button(ctrl_frame, text="Stop", command=self.stop, state="disabled")
        self.btn_stop.grid(row=0, column=1, padx=4, pady=4, sticky="ew")

        # Toggles
        ttk.Checkbutton(ctrl_frame, text="Enable OCR", variable=self.var_enable_ocr).grid(row=1, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(ctrl_frame, text="Enable Captioning", variable=self.var_enable_caption).grid(row=2, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(ctrl_frame, text="Enable Depth", variable=self.var_enable_depth).grid(row=3, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(ctrl_frame, text="Lightweight mode", variable=self.var_lightweight, command=self._on_lightweight_toggle).grid(row=4, column=0, columnspan=2, sticky="w")

        # Sliders / intervals
        ttk.Label(ctrl_frame, text="Frame skip (process every Nth frame)").grid(row=5, column=0, columnspan=2, sticky="w")
        ttk.Spinbox(ctrl_frame, from_=1, to=20, textvariable=self.var_frame_skip, width=5).grid(row=6, column=0, columnspan=2, sticky="w")

        ttk.Label(ctrl_frame, text="OCR interval (s)").grid(row=7, column=0, columnspan=2, sticky="w")
        ttk.Spinbox(ctrl_frame, from_=0.5, to=30.0, increment=0.5, textvariable=self.var_ocr_interval, width=6).grid(row=8, column=0, sticky="w")
        ttk.Label(ctrl_frame, text="Caption interval (s)").grid(row=9, column=0, columnspan=2, sticky="w")
        ttk.Spinbox(ctrl_frame, from_=2.0, to=60.0, increment=1.0, textvariable=self.var_caption_interval, width=6).grid(row=10, column=0, sticky="w")
        ttk.Label(ctrl_frame, text="Depth interval (s)").grid(row=11, column=0, columnspan=2, sticky="w")
        ttk.Spinbox(ctrl_frame, from_=0.5, to=30.0, increment=0.5, textvariable=self.var_depth_interval, width=6).grid(row=12, column=0, sticky="w")

        ttk.Label(ctrl_frame, text="Confidence threshold").grid(row=13, column=0, columnspan=2, sticky="w")
        ttk.Spinbox(ctrl_frame, from_=0.1, to=0.9, increment=0.05, textvariable=self.var_conf_threshold, width=6).grid(row=14, column=0, sticky="w")

        # Lightweight presets
        ttk.Button(ctrl_frame, text="Apply Lightweight Preset", command=self.apply_lightweight_preset).grid(row=15, column=0, columnspan=2, pady=(6,0), sticky="ew")

        # Status / logs
        status_frame = ttk.LabelFrame(root, text="Status / Log")
        status_frame.grid(row=1, column=0, columnspan=2, padx=6, pady=6, sticky="nsew")
        self.log_box = scrolledtext.ScrolledText(status_frame, height=10, state="disabled")
        self.log_box.grid(row=0, column=0, sticky="nsew")

        # Layout expand
        root.columnconfigure(0, weight=1)
        root.columnconfigure(1, weight=0)
        root.rowconfigure(0, weight=1)
        status_frame.columnconfigure(0, weight=1)
        status_frame.rowconfigure(0, weight=1)

    def log(self, *args):
        txt = " ".join(str(a) for a in args)
        print(txt)
        self.log_box.configure(state="normal")
        self.log_box.insert("end", f"{time.strftime('%H:%M:%S')} {txt}\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def _on_lightweight_toggle(self):
        if self.var_lightweight.get():
            self.apply_lightweight_preset()
            self.log("Lightweight mode ON (heavy models will be disabled until restart).")
        else:
            self.log("Lightweight mode OFF. Enable caption/depth if desired, but they may be slow.")

    def apply_lightweight_preset(self):
        # Turn off heavy modules and set high intervals to reduce CPU use
        self.var_enable_caption.set(False)
        self.var_enable_depth.set(False)
        self.var_enable_ocr.set(True)
        self.var_frame_skip.set(5)
        self.var_ocr_interval.set(3.0)
        self.var_caption_interval.set(20.0)
        self.var_depth_interval.set(10.0)
        self.var_conf_threshold.set(0.4)
        self.log("Applied lightweight preset.")

    def start(self):
        if self.running:
            return
        self.log("Starting capture...")
        self.running = True
        self.stop_event.clear()
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self._init_models_async()

    def stop(self):
        if not self.running:
            return
        self.log("Stopping capture...")
        self.stop_event.set()
        self.running = False
        self.btn_start.config(state="normal")
        self.btn_stop.config(state="disabled")
        # close camera if open
        if self.cap and self.cap.isOpened():
            try:
                self.cap.release()
            except Exception:
                pass
        # clear preview
        self.video_label.config(image="")
        self.log("Stopped.")

    def _init_models_async(self):
        # Initialize models in background thread to avoid blocking UI
        th = threading.Thread(target=self._init_models_and_start_capture, daemon=True)
        th.start()

    def _init_models_and_start_capture(self):
        try:
            self.log("Initializing models (may take a moment)...")

            # TTS
            if init_tts is not None:
                try:
                    self.tts = init_tts()
                except Exception as e:
                    self.log("TTS init error:", e)
                    self.tts = None
            else:
                self.tts = None

            # YOLO
            if init_yolo is not None:
                try:
                    # choose small model for slow CPU
                    model_path = DEFAULT_MODEL
                    self.yolo_model, self.yolo_names = init_yolo(model_path)
                except Exception as e:
                    self.log("YOLO init error:", e)
                    self.yolo_model, self.yolo_names = None, {}
            else:
                self.yolo_model, self.yolo_names = None, {}

            # OCR (only if enabled and not lightweight)
            if self.var_enable_ocr.get() and init_ocr is not None:
                try:
                    self.ocr_reader = init_ocr(['en'], gpu=False)
                except Exception as e:
                    self.log("OCR init error:", e)
                    self.ocr_reader = None
            else:
                self.ocr_reader = None

            # Caption
            if self.var_enable_caption.get() and init_blip is not None and not self.var_lightweight.get():
                try:
                    self.blip_processor, self.blip_model = init_blip()
                except Exception as e:
                    self.log("BLIP init error:", e)
                    self.blip_processor, self.blip_model = None, None
            else:
                self.blip_processor, self.blip_model = None, None

            # MiDaS
            if self.var_enable_depth.get() and init_midas is not None and not self.var_lightweight.get():
                try:
                    self.midas_model, self.midas_transform = init_midas()
                except Exception as e:
                    self.log("MiDaS init error:", e)
                    self.midas_model, self.midas_transform = None, None
            else:
                self.midas_model, self.midas_transform = None, None

            # Start capture thread
            self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.capture_thread.start()
            self.log("Capture thread started.")
        except Exception as e:
            self.log("Initialization failed:", e)
            messagebox.showerror("Init error", f"Failed to initialize models: {e}")
            self.stop()

    def _capture_loop(self):
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                self.log("Cannot open webcam. Make sure no other app is using it.")
                self.stop()
                return
        except Exception as e:
            self.log("Camera open error:", e)
            self.stop()
            return

        frame_skip = max(1, int(self.var_frame_skip.get()))
        frame_idx = 0

        # Main loop
        while not self.stop_event.is_set():
            ret, frame = self.cap.read()
            if not ret:
                self.log("Frame read failed.")
                break

            frame_idx += 1

            # Show preview (scaled)
            preview = self._prepare_preview(frame)
            self._update_preview(preview)

            # Only process every Nth frame
            if (frame_idx % frame_skip) != 0:
                # small sleep to avoid maxing CPU in tight loops
                time.sleep(0.01)
                continue

            now = time.time()
            message_parts = []

            # 1) YOLO detection (fast)
            objects = []
            try:
                if detect_objects is not None and self.yolo_model is not None:
                    objects = detect_objects(frame, self.yolo_model, self.yolo_names, conf_threshold=self.var_conf_threshold.get())
            except Exception as e:
                self.log("Detection error:", e)

            # 2) OCR (periodic)
            ocr_texts = []
            if self.var_enable_ocr.get() and self.ocr_reader is not None:
                if now - self.last_ocr_time >= float(self.var_ocr_interval.get()):
                    try:
                        ocr_texts = run_ocr(frame, self.ocr_reader)
                        self.last_ocr_time = now
                    except Exception as e:
                        self.log("OCR run error:", e)

            # 3) Depth
            depth_val = None
            if self.var_enable_depth.get() and self.midas_model is not None:
                if now - self.last_depth_time >= float(self.var_depth_interval.get()):
                    try:
                        depth_val = estimate_depth(frame, self.midas_model, self.midas_transform)
                        self.last_depth_time = now
                    except Exception as e:
                        self.log("Depth error:", e)

            # 4) Caption
            caption = None
            if self.var_enable_caption.get() and self.blip_model is not None:
                if now - self.last_caption_time >= float(self.var_caption_interval.get()):
                    try:
                        caption = generate_caption(frame, self.blip_processor, self.blip_model)
                        self.last_caption_time = now
                    except Exception as e:
                        self.log("Caption error:", e)

            # 5) Prioritize & speak (use your utils if available)
            try:
                if prioritize_and_format is not None:
                    msg, _ = prioritize_and_format(objects, ocr_texts, caption, depth_val,
                                                   object_announce_interval=1.0,
                                                   last_object_time_holder=self.last_obj_time)
                else:
                    # fallback: simple formatting
                    parts = []
                    if objects:
                        parts.append(f"{objects[0][0]} ahead")
                    if ocr_texts:
                        parts.append("Text: " + ocr_texts[0][0])
                    if depth_val is not None and depth_val < 0.22:
                        parts.append("Warning: object very close")
                    if caption:
                        parts.append("Scene: " + caption)
                    msg = ". ".join(parts) if parts else None
            except Exception as e:
                self.log("Prioritization error:", e)
                msg = None

            # throttle speech
            if msg and (now - self.last_speak) >= SPEAK_MIN_INTERVAL:
                self.log("Speak:", msg)
                if speak_async is not None and self.tts is not None:
                    try:
                        speak_async(self.tts, msg)
                    except Exception as e:
                        self.log("TTS speak error:", e)
                else:
                    self.log("[TTS disabled] " + msg)
                self.last_speak = now

            # Draw overlay for debugging (optional)
            try:
                if draw_overlay is not None:
                    overlayed = draw_overlay(frame.copy(), objects=objects, ocr_texts=ocr_texts, caption=caption if caption else None, depth_val=depth_val)
                    # update preview with overlay
                    self._update_preview(self._prepare_preview(overlayed))
            except Exception:
                pass

            # slight sleep to be polite to CPU
            time.sleep(0.01)

        # cleanup
        try:
            if self.cap and self.cap.isOpened():
                self.cap.release()
        except Exception:
            pass
        self.log("Capture loop ended.")

    def _prepare_preview(self, frame, max_size=640):
        # scale frame for preview
        h, w = frame.shape[:2]
        scale = min(1.0, max_size / max(w, h))
        if scale < 1.0:
            frame = cv2.resize(frame, (int(w*scale), int(h*scale)))
        # convert BGR -> RGB -> PIL Image
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(img)
        return pil

    def _update_preview(self, pil_image):
        # called from capture thread; use Tkinter-safe method via after()
        def _set():
            imgtk = ImageTk.PhotoImage(pil_image)
            self.video_label.imgtk = imgtk  # keep reference
            self.video_label.config(image=imgtk)
        try:
            self.root.after(0, _set)
        except Exception:
            pass

def main():
    root = tk.Tk()
    app = App(root)
    root.protocol("WM_DELETE_WINDOW", lambda: (app.stop(), root.destroy()))
    root.mainloop()

if __name__ == "__main__":
    main()
