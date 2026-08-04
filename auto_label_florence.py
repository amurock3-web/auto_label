print("script started")
import os
import cv2
import json
import shutil

from florence_detector import (load_florence_model,
                                detect_elements_florence)
from ocr_easyocr import detect_text_easyocr
from merge_elements import compute_iou
from to_yolo import convert_to_yolo

# ── config ──────────────────────────
INPUT_FOLDER  = "screenshots"
OUTPUT_FOLDER = "labels_florence"
TEMP_FOLDER   = "temp"
# ────────────────────────────────────

def process_image(img_path, model, processor):
    name = os.path.basename(img_path)
    name_no_ext = os.path.splitext(name)[0]
    print(f"\nProcessing: {name}")

    img = cv2.imread(img_path)
    if img is None:
        print(f"  Could not read image, skipping")
        return
    img_h, img_w = img.shape[:2]
    print(f"  Size: {img_w}x{img_h}")

    # Stage 1 — Florence-2 detection
    print("  Stage 1: Florence-2 OD detection...")
    florence_elements, img_w, img_h = detect_elements_florence(
        img_path, model, processor
    )

    # Stage 2 — EasyOCR text detection
    print("  Stage 2: EasyOCR text detection...")
    ocr_json = detect_text_easyocr(img_path, TEMP_FOLDER)

    # Stage 3 — merge
    print("  Stage 3: Merging elements...")
    with open(ocr_json) as f:
        ocr_data = json.load(f)
    texts = ocr_data.get('texts', [])

    text_elements = []
    for t in texts:
        text_elements.append({
            "type": "Text",
            "content": t['content'],
            "col_min": t['column_min'],
            "row_min": t['row_min'],
            "col_max": t['column_max'],
            "row_max": t['row_max'],
        })

    # merge — text takes priority
    merged = list(text_elements)
    for f_elem in florence_elements:
        # skip if already Text type — EasyOCR handles text better
        if f_elem['type'] == 'Text':
            continue
        box_f = [f_elem['col_min'], f_elem['row_min'],
                 f_elem['col_max'], f_elem['row_max']]
        f_area = ((f_elem['col_max'] - f_elem['col_min']) *
                  (f_elem['row_max'] - f_elem['row_min']))
        overlaps = False
        for t in text_elements:
            box_t = [t['col_min'], t['row_min'],
                     t['col_max'], t['row_max']]
            t_area = ((t['col_max'] - t['col_min']) *
                      (t['row_max'] - t['row_min']))
            iou = compute_iou(box_f, box_t)
            if iou > 0.5 and f_area < t_area * 3:
                overlaps = True
                break
        if not overlaps:
            merged.append(f_elem)

    print(f"  Merged: {len(merged)} total elements "
          f"({len(text_elements)} text + "
          f"{len(merged)-len(text_elements)} Florence)")

    # Stage 4 — save as YOLO
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    out_path = os.path.join(OUTPUT_FOLDER,
                            name_no_ext + '.txt')
    convert_to_yolo(merged, img_w, img_h, out_path)

def main():
    os.makedirs(INPUT_FOLDER, exist_ok=True)
    os.makedirs(TEMP_FOLDER, exist_ok=True)
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    shutil.copy('classes.txt',
                os.path.join(OUTPUT_FOLDER, 'classes.txt'))

    # load Florence-2 once — reuse for all images
    model, processor = load_florence_model()

    supported = ('.jpg', '.jpeg', '.png', '.bmp')
    images = [
        os.path.join(INPUT_FOLDER, f)
        for f in os.listdir(INPUT_FOLDER)
        if f.lower().endswith(supported)
    ]

    if not images:
        print(f"\nNo images found in '{INPUT_FOLDER}'")
        return

    print(f"Found {len(images)} screenshots to process")
    for img_path in images:
        try:
            process_image(img_path, model, processor)
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            continue

    print(f"\nDone! Labels saved to '{OUTPUT_FOLDER}/'")
    print("Open in LabelImg to verify:")
    print(f"  labelImg {INPUT_FOLDER} "
          f"classes.txt {OUTPUT_FOLDER}")

if __name__ == "__main__":
    main()