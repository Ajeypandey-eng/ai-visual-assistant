"""
ocr_reader.py
Initialize and run EasyOCR for scene text reading.
"""

from typing import List, Tuple

def init_ocr(langs=['en'], gpu=False):
    """
    Initialize EasyOCR reader. Returns reader or None on failure.
    """
    try:
        import easyocr
        reader = easyocr.Reader(langs, gpu=gpu)
        print("[ocr_reader] EasyOCR initialized (gpu={})".format(gpu))
        return reader
    except Exception as e:
        print("[ocr_reader] EasyOCR init failed:", e)
        return None

def run_ocr(frame, reader, prob_threshold: float = 0.4):
    """
    Run OCR on BGR frame (grayscale conversion inside).
    Returns list of (text, prob).
    """
    if reader is None:
        return []
    try:
        import cv2
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        results = reader.readtext(gray)
        texts = []
        for bbox, text, prob in results:
            if prob >= prob_threshold and text.strip():
                texts.append((text.strip(), float(prob)))
        return texts
    except Exception as e:
        print("[ocr_reader] OCR error:", e)
        return []
