"""
captioning.py
BLIP image captioning wrapper using Hugging Face transformers.
"""

from typing import Optional

def init_blip(device: Optional[str] = None):
    """
    Load BLIP processor and model. Returns (processor, model) or (None, None).
    device: "cpu" or "cuda" (auto-detected if None)
    """
    try:
        import torch
        from transformers import BlipProcessor, BlipForConditionalGeneration
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)
        print(f"[captioning] BLIP loaded on {device}")
        return processor, model
    except Exception as e:
        print("[captioning] BLIP init failed:", e)
        return None, None

def generate_caption(frame, processor, model, max_tokens: int = 30):
    """
    Generate one-sentence caption for a BGR frame.
    Returns string or None.
    """
    if processor is None or model is None:
        return None
    try:
        from PIL import Image
        import cv2
        import torch
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        inputs = processor(images=img, return_tensors="pt").to(next(model.parameters()).device)
        out = model.generate(**inputs, max_new_tokens=max_tokens)
        caption = processor.decode(out[0], skip_special_tokens=True)
        return caption
    except Exception as e:
        print("[captioning] Caption error:", e)
        return None
