import json
import os
from os.path import join as pjoin

def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    return intersection / union if union > 0 else 0

def merge_elements(compo_json_path, ocr_json_path,
                   img_w, img_h):
    with open(compo_json_path) as f:
        compo_data = json.load(f)
    compos = compo_data.get('compos', [])

    with open(ocr_json_path) as f:
        ocr_data = json.load(f)
    texts = ocr_data.get('texts', [])

    merged = []

    for t in texts:
        merged.append({
            "type": "Text",
            "content": t['content'],
            "col_min": t['column_min'],
            "row_min": t['row_min'],
            "col_max": t['column_max'],
            "row_max": t['row_max'],
        })

    for c in compos:
        box_c = [c['column_min'], c['row_min'],
                 c['column_max'], c['row_max']]
        overlaps = False
        for t in texts:
            box_t = [t['column_min'], t['row_min'],
                     t['column_max'], t['row_max']]
            if compute_iou(box_c, box_t) > 0.3:
                overlaps = True
                break
        if not overlaps:
            merged.append({
                "type": c.get('class', 'Compo'),
                "content": None,
                "col_min": c['column_min'],
                "row_min": c['row_min'],
                "col_max": c['column_max'],
                "row_max": c['row_max'],
            })

    print(f"  Merged: {len(merged)} total elements "
          f"({len(texts)} text + "
          f"{len(merged)-len(texts)} compo)")
    return merged