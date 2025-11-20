"""
main.py
Orchestration file. Uses the modular components to run the assistant.
"""

import time
from collections import deque

# Config
CONFIDENCE_THRESHOLD = 0.35
SPEAK_MIN_INTERVAL = 1.2
OBJECT_INTERVAL = 1.0
OCR_INTERVAL = 2.0
CAPTION_INTERVAL = 5.0
DEPTH_INTERVAL = 1.5

ENABLE_OCR = True
ENABLE_CAPTION = True
ENABLE_DEPTH = True

def main():
    import cv2
    # lazy imports of our modules
    from object_detection import init_yolo, detect_objects
    from ocr_reader import init_ocr, run_ocr
    from captioning import init_blip, generate_caption
    from depth_estimator import init_midas, estimate_depth
    from utils import init_tts, speak_async, prioritize_and_format, draw_overlay

    print("[main] Initializing models... this may take a moment.")

    # init TTS
    tts = init_tts()  # (engine, lock) or (None, None)

    # YOLO
    yolo_model, yolo_names = init_yolo("yolov8n.pt")

    # OCR
    ocr_reader = init_ocr(['en'], gpu=False) if ENABLE_OCR else None

    # BLIP
    blip_processor, blip_model = (None, None)
    if ENABLE_CAPTION:
        blip_processor, blip_model = init_blip()

    # MiDaS
    midas_model, midas_transform = (None, None)
    if ENABLE_DEPTH:
        midas_model, midas_transform = init_midas()

    # state timers
    last_ocr = 0.0
    last_caption = 0.0
    last_depth = 0.0
    last_speak = 0.0
    last_obj_state = {'t': 0.0}  # used by prioritizer to throttle object announcements

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[main] Cannot open webcam.")
        return

    print("[main] Starting loop. Press 'q' on the window to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[main] Frame capture failed.")
            break

        now = time.time()

        # run YOLO (every frame for responsiveness)
        objects = detect_objects(frame, yolo_model, yolo_names, conf_threshold=CONFIDENCE_THRESHOLD)

        # OCR (periodic)
        ocr_texts = []
        if ENABLE_OCR and (now - last_ocr >= OCR_INTERVAL):
            ocr_texts = run_ocr(frame, ocr_reader)
            last_ocr = now

        # Depth (periodic)
        depth_val = None
        if ENABLE_DEPTH and (now - last_depth >= DEPTH_INTERVAL):
            depth_val = estimate_depth(frame, midas_model, midas_transform)
            last_depth = now

        # Caption (periodic)
        caption = None
        if ENABLE_CAPTION and (now - last_caption >= CAPTION_INTERVAL):
            caption = generate_caption(frame, blip_processor, blip_model)
            last_caption = now

        # Build message
        message, caption_flag = prioritize_and_format(
            objects, ocr_texts, caption, depth_val,
            object_announce_interval=OBJECT_INTERVAL,
            last_object_time_holder=last_obj_state
        )

        # speak with global throttle
        if message and (now - last_speak) >= SPEAK_MIN_INTERVAL:
            print("[main] SPEAK:", message)
            speak_async(tts, message)
            last_speak = now

        # draw debug overlay and display
        display = frame.copy()
        display = draw_overlay(display, objects=objects, ocr_texts=ocr_texts, caption=caption if caption_flag else None, depth_val=depth_val)
        cv2.imshow("AI Visual Assistant (press q to quit)", display)

        key = cv2.waitKey(1)
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
