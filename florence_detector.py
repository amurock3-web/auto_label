import cv2
import torch
import numpy as np
from PIL import Image
from unittest.mock import patch
from transformers import AutoProcessor, AutoModelForCausalLM
from transformers.dynamic_module_utils import get_imports
import os

# ── CPU fix for Florence-2 ──────────────────────────
def fixed_get_imports(filename):
    imports = get_imports(filename)
    if str(filename).endswith("modeling_florence2.py"):
        if "flash_attn" in imports:
            imports.remove("flash_attn")
    return imports
# ────────────────────────────────────────────────────

# map Florence-2 detected labels to our OTT classes
FLORENCE_CLASS_MAP = {
    # posters / images
    "poster":        "Image",
    "movie poster":  "Image",
    "thumbnail":     "Image",
    "image":         "Image",
    "photo":         "Image",
    "picture":       "Image",
    "banner":        "Image",
    "artwork":       "Image",
    "cover":         "Image",

    # text
    "text":          "Text",
    "label":         "Text",
    "title":         "Text",
    "caption":       "Text",
    "heading":       "Text",

    # icons
    "icon":          "Icon",
    "logo":          "Icon",
    "symbol":        "Icon",
    "badge":         "Icon",
    "button icon":   "Icon",

    # buttons / components
    "button":        "Compo",
    "tab":           "Compo",
    "menu":          "Compo",
    "link":          "Compo",
    "card":          "Compo",
    "widget":        "Compo",
    "checkbox":      "Compo",
    "toggle":        "Compo",
    "input":         "Compo",

    # navigation / bars
    "navigation bar": "Block",
    "navbar":         "Block",
    "toolbar":        "Block",
    "navigation":     "Block",
    "bar":            "Block",
    "menu bar":       "Block",
    "tab bar":        "Block",
    "status bar":     "Block",
}

def map_to_ott_class(label):
    label_lower = label.lower().strip()

    # direct match
    if label_lower in FLORENCE_CLASS_MAP:
        return FLORENCE_CLASS_MAP[label_lower]

    # partial match
    for key, val in FLORENCE_CLASS_MAP.items():
        if key in label_lower or label_lower in key:
            return val

    # default — unknown label treated as Compo
    return "Compo"

def load_florence_model():
    model_id = "microsoft/Florence-2-base"
    dtype = torch.float32  # CPU needs float32

    print("Loading Florence-2 model (first run downloads ~230MB)...")
    with patch("transformers.dynamic_module_utils.get_imports",
               fixed_get_imports):
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            attn_implementation="sdpa",
            torch_dtype=dtype,
            trust_remote_code=True
        )
    processor = AutoProcessor.from_pretrained(
        model_id,
        trust_remote_code=True
    )
    model.eval()
    print("Florence-2 model loaded")
    return model, processor

def detect_elements_florence(img_path, model, processor,
                              conf_threshold=0.3):
    img_cv = cv2.imread(img_path)
    img_h, img_w = img_cv.shape[:2]

    # florence needs PIL image
    img_pil = Image.open(img_path).convert("RGB")

    print("  Running Florence-2 OD task...")
    task = "<OD>"
    inputs = processor(
        text=task,
        images=img_pil,
        return_tensors="pt"
    )

    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            early_stopping=False,
            do_sample=False,
            num_beams=3,
        )

    generated_text = processor.batch_decode(
        generated_ids,
        skip_special_tokens=False
    )[0]

    parsed = processor.post_process_generation(
        generated_text,
        task=task,
        image_size=(img_pil.width, img_pil.height)
    )

    detections = parsed.get("<OD>", {})
    boxes  = detections.get("bboxes", [])
    labels = detections.get("labels", [])

    print(f"  Florence-2 found {len(boxes)} objects")

    elements = []
    for bbox, label in zip(boxes, labels):
        x1, y1, x2, y2 = [int(v) for v in bbox]

        # clamp to image bounds
        x1 = max(0, min(x1, img_w))
        y1 = max(0, min(y1, img_h))
        x2 = max(0, min(x2, img_w))
        y2 = max(0, min(y2, img_h))

        w = x2 - x1
        h = y2 - y1

        # skip tiny boxes
        if w < 10 or h < 10:
            continue

        # skip status bar
        rel_y = y1 / img_h
        rel_h = h / img_h
        if rel_y < 0.04 and rel_h < 0.04:
            continue

        ott_class = map_to_ott_class(label)

        elements.append({
            "type": ott_class,
            "content": None,
            "col_min": x1,
            "row_min": y1,
            "col_max": x2,
            "row_max": y2,
            "florence_label": label
        })

        print(f"    {label} -> {ott_class} "
              f"({x1},{y1},{x2},{y2})")

    return elements, img_w, img_h