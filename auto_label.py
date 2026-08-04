print("script started")
import os
import sys
import cv2
import json

from sam_detector import load_sam_model, detect_elements_sam
from ocr_easyocr import detect_text_easyocr
from merge_elements import compute_iou
from to_yolo import convert_to_yolo

# ── config ──────────────────────────
INPUT_FOLDER  = "screenshots"
OUTPUT_FOLDER = "labels"
TEMP_FOLDER   = "temp"
# ────────────────────────────────────

def process_image(img_path, sam_model):
    name = os.path.basename(img_path)
    name_no_ext = os.path.splitext(name)[0]
    print(f"\nProcessing: {name}")

    img = cv2.imread(img_path)
    if img is None:
        print(f"  Could not read image, skipping")
        return
    img_h, img_w = img.shape[:2]
    print(f"  Size: {img_w}x{img_h}")

    # Stage 1 — SAM element detection
    print("  Stage 1: MobileSAM detection...")
    sam_elements, img_w, img_h = detect_elements_sam(
        img_path, sam_model
    )

    # Stage 2 — EasyOCR text detection
    print("  Stage 2: EasyOCR text detection...")
    ocr_json = detect_text_easyocr(img_path, TEMP_FOLDER)

    # Stage 3 — merge
    print("  Stage 3: Merging elements...")
    with open(ocr_json) as f:
        ocr_data = json.load(f)
    texts = ocr_data.get('texts', [])

    # convert ocr texts to unified format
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

    # merge SAM + text
    # text takes priority but large SAM regions
    # (posters) are never dropped by small text boxes
    merged = list(text_elements)
    for s in sam_elements:
        box_s = [s['col_min'], s['row_min'],
                 s['col_max'], s['row_max']]
        sam_area = ((s['col_max'] - s['col_min']) *
                    (s['row_max'] - s['row_min']))
        overlaps = False
        for t in text_elements:
            box_t = [t['col_min'], t['row_min'],
                     t['col_max'], t['row_max']]
            text_area = ((t['col_max'] - t['col_min']) *
                         (t['row_max'] - t['row_min']))
            iou = compute_iou(box_s, box_t)
            # only drop SAM region if high overlap
            # AND SAM region is not much larger than text
            if iou > 0.5 and sam_area < text_area * 3:
                overlaps = True
                break
        if not overlaps:
            merged.append(s)

    print(f"  Merged: {len(merged)} total elements "
          f"({len(text_elements)} text + "
          f"{len(merged)-len(text_elements)} SAM)")

    # Stage 4 — save as YOLO
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    
    out_path = os.path.join(OUTPUT_FOLDER,
                            name_no_ext + '.txt')
    convert_to_yolo(merged, img_w, img_h, out_path)

def main():
    os.makedirs(INPUT_FOLDER, exist_ok=True)
    os.makedirs(TEMP_FOLDER, exist_ok=True)

    # load SAM once — reuse for all images
    print("Loading MobileSAM model...")
    sam_model = load_sam_model("mobile_sam.pt")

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
            process_image(img_path, sam_model)
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            continue

    print(f"\nDone! YOLO labels saved to '{OUTPUT_FOLDER}/'")
    print("Open in LabelImg to verify:")
    print(f"  labelImg {INPUT_FOLDER} "
          f"classes.txt {OUTPUT_FOLDER}")

if __name__ == "__main__":
    main()