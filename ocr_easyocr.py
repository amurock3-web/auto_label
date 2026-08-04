import easyocr
import cv2
import json
import os
from os.path import join as pjoin

def detect_text_easyocr(img_path, output_root):
    reader = easyocr.Reader(['en'], gpu=False)
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    results = reader.readtext(img_path)

    texts = []
    for i, (box_points, content, confidence) in enumerate(results):
        if confidence < 0.4:
            continue
        xs = [pt[0] for pt in box_points]
        ys = [pt[1] for pt in box_points]
        col_min = int(min(xs))
        col_max = int(max(xs))
        row_min = int(min(ys))
        row_max = int(max(ys))
        texts.append({
            "id": i,
            "content": content,
            "column_min": col_min,
            "row_min": row_min,
            "column_max": col_max,
            "row_max": row_max,
            "width": col_max - col_min,
            "height": row_max - row_min
        })

    output = {"img_shape": [h, w, 3], "texts": texts}
    name = os.path.basename(img_path)[:-4]
    ocr_dir = pjoin(output_root, 'ocr')
    os.makedirs(ocr_dir, exist_ok=True)
    out_path = pjoin(ocr_dir, name + '.json')
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=4)

    print(f"  OCR found {len(texts)} text elements")
    return out_path