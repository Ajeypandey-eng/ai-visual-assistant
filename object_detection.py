"""
object_detection.py
Simple wrapper to initialize and run YOLOv8 (ultralytics).
"""

from typing import List, Tuple

def init_yolo(model_path: str = "yolov8n.pt"):
    """
    Initialize and return a YOLO model object.
    Returns None if loading fails.
    """
    try:
        from ultralytics import YOLO
        import torch
        # Workaround for PyTorch 2.6+ weights_only=True default
        # We attempt to allow the necessary globals if possible, or just load normally if ultralytics handles it.
        # If the user has a very new torch, we might need to whitelist the class.
        try:
            from ultralytics.nn.tasks import DetectionModel
            torch.serialization.add_safe_globals([DetectionModel])
        except ImportError:
            pass # Ultralytics might not expose it directly or it's already handled
        except AttributeError:
            pass # torch might be old

        model = YOLO(model_path)
        names = model.names
        print(f"[object_detection] Loaded YOLO model: {model_path}")
        return model, names
    except Exception as e:
        print("[object_detection] YOLO init failed:", e)
        return None, {}

def detect_objects(frame, model, names, conf_threshold: float = 0.35):
    """
    Run YOLO on a BGR frame.
    Returns list of tuples: (label: str, confidence: float, bbox: [x1,y1,x2,y2])
    If model is None, returns empty list.
    """
    if model is None:
        return []
    outputs = []
    try:
        res = model(frame, stream=False)[0]
        # Preferred modern API
        for box in getattr(res, "boxes", []):
            try:
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = names.get(cls, str(cls))
                xyxy = box.xyxy[0].tolist()  # [x1,y1,x2,y2]
                if conf >= conf_threshold:
                    outputs.append((label, conf, xyxy))
            except Exception:
                continue
    except Exception:
        # Fallback older API
        try:
            res2 = model(frame)
            for det in getattr(res2[0], "boxes").data.tolist():
                x1, y1, x2, y2, conf, cls = det
                if conf >= conf_threshold:
                    label = names.get(int(cls), str(int(cls)))
                    outputs.append((label, float(conf), [x1, y1, x2, y2]))
        except Exception as e:
            print("[object_detection] Detection error:", e)
    return outputs
