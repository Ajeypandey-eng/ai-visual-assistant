"""
depth_estimator.py
MiDaS wrapper for coarse monocular depth estimation.
"""

from typing import Optional

def init_midas(device: Optional[str] = None):
    """
    Initialize MiDaS small model. Returns (midas_model, transforms) or (None, None).
    """
    try:
        import torch
        midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
        transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        small_transform = transforms.small_transform
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        midas.to(device)
        print(f"[depth_estimator] MiDaS initialized on {device}")
        return midas, small_transform
    except Exception as e:
        print("[depth_estimator] MiDaS init failed:", e)
        return None, None

def estimate_depth(frame, midas, transform):
    """
    Return a coarse depth proxy value (smaller -> closer).
    If midas is None, returns None.
    """
    if midas is None:
        return None
    try:
        import torch
        import cv2
        import numpy as np
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inp = transform(img).to(next(midas.parameters()).device)
        with torch.no_grad():
            prediction = midas(inp.unsqueeze(0))
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=img.shape[:2],
                mode="bicubic",
                align_corners=False
            ).squeeze()
            depth_map = prediction.cpu().numpy()
            v = float(np.percentile(depth_map, 10))  # heuristic: lower percentile ~ close objects
            return v
    except Exception as e:
        print("[depth_estimator] Depth error:", e)
        return None
