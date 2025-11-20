"""
utils.py
Helpers: TTS (pyttsx3), prioritization / message formatting, overlay drawing.
"""

import threading
import time
from collections import deque

# TTS helpers
def init_tts():
    """
    Initialize pyttsx3 TTS engine. Returns engine or None.
    """
    try:
        import pyttsx3
        engine = pyttsx3.init()
        lock = threading.Lock()
        print("[utils] TTS initialized (pyttsx3).")
        return engine, lock
    except Exception as e:
        print("[utils] TTS init failed:", e)
        return None, None

def speak_async(engine_lock_tuple, text: str):
    """
    Speak text in background if engine available. engine_lock_tuple = (engine, lock)
    """
    engine, lock = engine_lock_tuple if engine_lock_tuple is not None else (None, None)
    if engine is None:
        print("[TTS disabled] " + text)
        return

    def _worker(t):
        with lock:
            engine.say(t)
            engine.runAndWait()
    th = threading.Thread(target=_worker, args=(text,), daemon=True)
    th.start()

# Prioritization + message formatting
RECENT_TEXTS = deque(maxlen=40)
PRIORITY_ORDER = ["person", "bicycle", "car", "chair", "door", "stair", "exit"]

def prioritize_and_format(objects, ocr_texts, caption, depth_val,
                          object_announce_interval=1.0,
                          depth_threshold=0.22,
                          last_object_time_holder=None):
    """
    Build a short message based on objects, ocr_texts, caption, depth.
    last_object_time_holder should be a dict-like with key 't' to maintain state across calls.
    Returns (message: str or None, did_announce_caption: bool)
    """
    now = time.time()
    parts = []
    did_caption = False

    # Objects
    if objects:
        grouped = {}
        for label, conf, bbox in objects:
            grouped.setdefault(label, []).append(conf)

        def label_score(lbl):
            try:
                pr = PRIORITY_ORDER.index(lbl)
                return len(PRIORITY_ORDER) - pr
            except ValueError:
                return 0

        best_label = None
        best_conf = 0.0
        best_metric = (-1, 0.0)
        for lbl, confs in grouped.items():
            conf = max(confs)
            metric = (label_score(lbl), conf)
            if metric > best_metric:
                best_metric = metric
                best_label = lbl
                best_conf = conf

        if best_label:
            last_obj_time = (last_object_time_holder.get('t', 0.0) if last_object_time_holder is not None else 0.0)
            if now - last_obj_time >= object_announce_interval:
                parts.append(f"{best_label} ahead")
                if last_object_time_holder is not None:
                    last_object_time_holder['t'] = now

    # OCR (speak fresh text only)
    if ocr_texts:
        for txt, prob in ocr_texts:
            norm = txt.strip().lower()
            if norm and norm not in RECENT_TEXTS:
                parts.append("Text: " + txt)
                RECENT_TEXTS.append(norm)
                break

    # Depth warning
    if depth_val is not None:
        # heuristic: lower number -> closer for MiDaS_small percentile output
        if depth_val < depth_threshold:
            parts.append("Warning: object very close")

    # Caption (optional and low priority)
    if caption:
        # caption frequency control left to caller; here we just include it when provided
        parts.append("Scene: " + caption)
        did_caption = True

    if not parts:
        return None, False

    # Combine short
    message = ". ".join(parts)
    if len(message) > 240:
        message = message[:240] + "..."
    return message, did_caption

# Overlay drawing (debug)
def draw_overlay(frame, objects=None, ocr_texts=None, caption=None, depth_val=None, max_lines=4):
    """
    Draw debug overlays onto frame (in-place) and return it.
    """
    import cv2
    h, w = frame.shape[:2]
    y = 20
    lines = []
    if objects:
        top = sorted(objects, key=lambda x: -x[1])[:3]
        lines.append("Objects: " + ", ".join(f"{o[0]}({o[1]:.2f})" for o in top))
    if ocr_texts:
        lines.append("OCR: " + ", ".join(t for t,_ in ocr_texts[:2]))
    if caption:
        short_cap = (caption[:80] + "...") if len(caption) > 80 else caption
        lines.append("Caption: " + short_cap)
    if depth_val is not None:
        lines.append(f"Depth: {depth_val:.3f}")
    for line in lines[:max_lines]:
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        y += 18
    return frame
