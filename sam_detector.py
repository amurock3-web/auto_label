import cv2
import numpy as np
import torch
from mobile_sam import sam_model_registry, SamAutomaticMaskGenerator

def load_sam_model(checkpoint_path="mobile_sam.pt"):
    model_type = "vit_t"
    device = "cpu"
    sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
    sam.to(device=device)
    sam.eval()
    print("MobileSAM model loaded")
    return sam

def classify_element(w, h, img_w, img_h, x, y):
    area_ratio = (w * h) / (img_w * img_h)
    aspect_ratio = w / h if h > 0 else 1

    rel_y = y / img_h
    rel_x = x / img_w
    rel_w = w / img_w
    rel_h = h / img_h

    # status bar top 4% — ignore
    if rel_y < 0.04 and rel_h < 0.04:
        return None

    # bottom navbar
    if rel_y > 0.88 and rel_w > 0.6:
        return "Block"

    # top navbar/header
    if rel_y < 0.10 and rel_w > 0.6:
        return "Block"

    # large square/portrait = poster
    if area_ratio > 0.04 and aspect_ratio < 2.0:
        return "Image"

    # wide short banner
    if rel_w > 0.7 and rel_h < 0.08:
        return "Block"

    # small square = icon
    if area_ratio < 0.008 and 0.6 < aspect_ratio < 1.6:
        return "Icon"

    # medium button
    if 0.1 < rel_w < 0.5 and rel_h < 0.06:
        return "Compo"

    return "Compo"

def apply_nms(elements, iou_threshold=0.4):
    if not elements:
        return elements

    elements = sorted(
        elements,
        key=lambda e: (e['col_max'] - e['col_min']) *
                      (e['row_max'] - e['row_min']),
        reverse=True
    )

    kept = []
    suppressed = set()

    for i, a in enumerate(elements):
        if i in suppressed:
            continue
        kept.append(a)
        box_a = [a['col_min'], a['row_min'],
                 a['col_max'], a['row_max']]
        area_a = ((a['col_max'] - a['col_min']) *
                  (a['row_max'] - a['row_min']))

        for j, b in enumerate(elements):
            if j <= i or j in suppressed:
                continue
            if a['type'] != b['type']:
                continue
            box_b = [b['col_min'], b['row_min'],
                     b['col_max'], b['row_max']]

            x1 = max(box_a[0], box_b[0])
            y1 = max(box_a[1], box_b[1])
            x2 = min(box_a[2], box_b[2])
            y2 = min(box_a[3], box_b[3])
            intersection = max(0, x2 - x1) * max(0, y2 - y1)
            area_b = ((b['col_max'] - b['col_min']) *
                      (b['row_max'] - b['row_min']))
            union = area_a + area_b - intersection
            iou = intersection / union if union > 0 else 0

            if iou > iou_threshold:
                suppressed.add(j)

    print(f"  NMS: {len(elements)} -> {len(kept)} elements")
    return kept

def detect_elements_sam(img_path, sam_model,
                        min_area=1500, max_area_ratio=0.8):
    img = cv2.imread(img_path)
    img_h, img_w = img.shape[:2]
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    mask_generator = SamAutomaticMaskGenerator(
        model=sam_model,
        points_per_side=16,
        pred_iou_thresh=0.88,
        stability_score_thresh=0.95,
        min_mask_region_area=min_area,
    )

    print("  Running MobileSAM segmentation...")
    masks = mask_generator.generate(img_rgb)
    print(f"  SAM found {len(masks)} raw segments")

    elements = []
    max_area = img_h * img_w * max_area_ratio

    for mask in masks:
        bbox = mask['bbox']
        area = mask['area']

        x = int(bbox[0])
        y = int(bbox[1])
        w = int(bbox[2])
        h = int(bbox[3])

        if area < min_area:
            continue
        if area > max_area:
            continue
        if w < 10 or h < 10:
            continue

        elem_type = classify_element(w, h, img_w, img_h, x, y)
        if elem_type is None:
            continue

        elements.append({
            "type": elem_type,
            "content": None,
            "col_min": x,
            "row_min": y,
            "col_max": x + w,
            "row_max": y + h,
        })

    print(f"  After filtering: {len(elements)} elements")
    elements = apply_nms(elements, iou_threshold=0.4)
    return elements, img_w, img_h