import cv2
import numpy as np
import json
import os
from PIL import Image
import easyocr
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from sam_detector import load_sam_model, detect_elements_sam
from embedding_comparator import (load_embedding_model,
                                   compare_visual)

# ── config ──────────────────────────────────────────
TEMPLATE_PATH   = "compare/template.png"
PRODUCTION_PATH = "compare/production.png"

SIMILARITY_THRESHOLD = 0.75  # below this = visual mismatch
POSITION_THRESHOLD   = 0.05  # 5% of screen
SIZE_THRESHOLD       = 0.02  # 2% area difference

# ── OCR ─────────────────────────────────────────────
reader = easyocr.Reader(['en'], gpu=False)

# ── helpers ─────────────────────────────────────────
def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    intersection = max(0, x2-x1) * max(0, y2-y1)
    area1 = (box1[2]-box1[0]) * (box1[3]-box1[1])
    area2 = (box2[2]-box2[0]) * (box2[3]-box2[1])
    union = area1 + area2 - intersection
    return intersection / union if union > 0 else 0

def get_text(img, elem):
    crop = img[
        elem['row_min']:elem['row_max'],
        elem['col_min']:elem['col_max']
    ]
    if crop.size == 0:
        return ""
    results = reader.readtext(crop)
    return " ".join([r[1] for r in results]).strip()

def normalize(elements, img_w, img_h):
    for e in elements:
        e['nx'] = (e['col_min'] + e['col_max']) / 2 / img_w
        e['ny'] = (e['row_min'] + e['row_max']) / 2 / img_h
        e['nw'] = (e['col_max'] - e['col_min']) / img_w
        e['nh'] = (e['row_max'] - e['row_min']) / img_h
    return elements

def match_elements(list_a, list_b, max_dist=0.1):
    matches = []
    unmatched_a = []
    used_b = set()

    for i, a in enumerate(list_a):
        best = None
        best_dist = max_dist
        best_j = None

        for j, b in enumerate(list_b):
            if j in used_b:
                continue
            if a['type'] != b['type']:
                continue
            dist = ((a['nx']-b['nx'])**2 +
                    (a['ny']-b['ny'])**2) ** 0.5
            if dist < best_dist:
                best = b
                best_dist = dist
                best_j = j

        if best is not None:
            matches.append((a, best))
            used_b.add(best_j)
        else:
            unmatched_a.append(a)

    unmatched_b_elems = [
        list_b[j] for j in range(len(list_b))
        if j not in used_b
    ]
    return matches, unmatched_a, unmatched_b_elems

# ── full comparison ──────────────────────────────────
def compare(template_path, production_path,
            sam_model, embedding_model):
    print("\nLoading images...")
    img_t = cv2.imread(template_path)
    img_p = cv2.imread(production_path)

    if img_t is None:
        print(f"Cannot read: {template_path}")
        return
    if img_p is None:
        print(f"Cannot read: {production_path}")
        return

    h_t, w_t = img_t.shape[:2]
    h_p, w_p = img_p.shape[:2]
    print(f"Template: {w_t}x{h_t}")
    print(f"Production: {w_p}x{h_p}")

    # detect elements
    print("\nDetecting elements in template...")
    elems_t, _, _ = detect_elements_sam(
        template_path, sam_model)

    print("\nDetecting elements in production...")
    elems_p, _, _ = detect_elements_sam(
        production_path, sam_model)

    # normalize
    elems_t = normalize(elems_t, w_t, h_t)
    elems_p = normalize(elems_p, w_p, h_p)

    print(f"\nTemplate elements: {len(elems_t)}")
    print(f"Production elements: {len(elems_p)}")

    # match
    print("\nMatching elements...")
    matches, missing, extra = match_elements(
        elems_t, elems_p)

    print(f"Matched: {len(matches)}")
    print(f"Missing: {len(missing)}")
    print(f"Extra: {len(extra)}")

    # compare matched pairs
    print("\nComparing elements...")
    issues = []
    ok_pairs = []

    for t_elem, p_elem in matches:
        elem_issues = []

        # skip dynamic poster content
        if t_elem['type'] == 'Image':
            ok_pairs.append((t_elem, p_elem))
            continue

        # ── visual embedding check ──────────────────
        similarity, is_different = compare_visual(
            img_t, img_p,
            t_elem, p_elem,
            embedding_model,
            threshold=SIMILARITY_THRESHOLD
        )
        if is_different:
            elem_issues.append(
                f"visual mismatch "
                f"(similarity={similarity:.2f})")

        # ── position check ──────────────────────────
        dx = abs(t_elem['nx'] - p_elem['nx'])
        dy = abs(t_elem['ny'] - p_elem['ny'])
        if dx > POSITION_THRESHOLD or \
           dy > POSITION_THRESHOLD:
            elem_issues.append(
                f"position shifted "
                f"(dx={dx:.2f}, dy={dy:.2f})")

        # ── size check ──────────────────────────────
        area_t = t_elem['nw'] * t_elem['nh']
        area_p = p_elem['nw'] * p_elem['nh']
        size_diff = abs(area_t - area_p)
        if size_diff > SIZE_THRESHOLD:
            elem_issues.append(
                f"size mismatch "
                f"(diff={size_diff:.3f})")

        # ── orientation check ───────────────────────
        ratio_t = t_elem['nw'] / t_elem['nh'] \
            if t_elem['nh'] > 0 else 1
        ratio_p = p_elem['nw'] / p_elem['nh'] \
            if p_elem['nh'] > 0 else 1
        if ratio_t > 0 and \
           abs(ratio_t - ratio_p) / ratio_t > 0.25:
            elem_issues.append(
                f"orientation off "
                f"(template={ratio_t:.2f}, "
                f"production={ratio_p:.2f})")

        # ── text check ──────────────────────────────
        if t_elem['type'] == 'Text':
            text_t = get_text(img_t, t_elem)
            text_p = get_text(img_p, p_elem)
            if text_t and text_p and \
               text_t.lower() != text_p.lower():
                elem_issues.append(
                    f"text mismatch "
                    f"('{text_t}' vs '{text_p}')")

        if elem_issues:
            issues.append(
                (t_elem, p_elem, elem_issues))
        else:
            ok_pairs.append((t_elem, p_elem))

    # print report
    print("\n" + "="*50)
    print("COMPARISON REPORT")
    print("="*50)
    print(f"Total matched:   {len(matches)}")
    print(f"Issues found:    {len(issues)}")
    print(f"Missing:         {len(missing)}")
    print(f"Extra:           {len(extra)}")
    print("-"*50)

    if not issues and not missing and not extra:
        print("\n✅ Screens match perfectly")
    else:
        for t_e, p_e, elem_issues in issues:
            print(f"\n[{t_e['type']}] "
                  f"at ({t_e['col_min']},"
                  f"{t_e['row_min']}):")
            for issue in elem_issues:
                print(f"  ⚠ {issue}")

        for e in missing:
            print(f"\n[MISSING] {e['type']} "
                  f"at ({e['col_min']},"
                  f"{e['row_min']})")

        for e in extra:
            print(f"\n[EXTRA] {e['type']} "
                  f"at ({e['col_min']},"
                  f"{e['row_min']})")

    # visualize
    print("\nGenerating visual report...")
    visualize(img_t, img_p,
              ok_pairs, issues,
              missing, extra)

    return issues, missing, extra

# ── layout only comparison ───────────────────────────
def compare_layout_only(template_path, production_path,
                        sam_model):
    print("\n=== LAYOUT-ONLY COMPARISON ===")

    img_t = cv2.imread(template_path)
    img_p = cv2.imread(production_path)

    if img_t is None or img_p is None:
        print("Cannot read images")
        return

    h_t, w_t = img_t.shape[:2]
    h_p, w_p = img_p.shape[:2]

    print("Detecting elements in template...")
    elems_t, _, _ = detect_elements_sam(
        template_path, sam_model)

    print("Detecting elements in production...")
    elems_p, _, _ = detect_elements_sam(
        production_path, sam_model)

    elems_t = normalize(elems_t, w_t, h_t)
    elems_p = normalize(elems_p, w_p, h_p)

    matches, missing, extra = match_elements(
        elems_t, elems_p)

    issues = []
    ok_pairs = []

    for t_elem, p_elem in matches:
        elem_issues = []

        dx = abs(t_elem['nx'] - p_elem['nx'])
        dy = abs(t_elem['ny'] - p_elem['ny'])
        if dx > POSITION_THRESHOLD or \
           dy > POSITION_THRESHOLD:
            elem_issues.append(
                f"position shifted "
                f"(dx={dx:.2f}, dy={dy:.2f})")

        area_t = t_elem['nw'] * t_elem['nh']
        area_p = p_elem['nw'] * p_elem['nh']
        size_diff = abs(area_t - area_p)
        if size_diff > SIZE_THRESHOLD:
            elem_issues.append(
                f"size mismatch "
                f"(diff={size_diff:.3f})")

        ratio_t = t_elem['nw'] / t_elem['nh'] \
            if t_elem['nh'] > 0 else 1
        ratio_p = p_elem['nw'] / p_elem['nh'] \
            if p_elem['nh'] > 0 else 1
        if ratio_t > 0 and \
           abs(ratio_t - ratio_p) / ratio_t > 0.25:
            elem_issues.append(
                f"orientation off "
                f"(template={ratio_t:.2f}, "
                f"production={ratio_p:.2f})")

        if elem_issues:
            issues.append(
                (t_elem, p_elem, elem_issues))
        else:
            ok_pairs.append((t_elem, p_elem))

    print("="*50)
    print("LAYOUT REPORT")
    print("="*50)
    print(f"Matched:  {len(matches)}")
    print(f"Issues:   {len(issues)}")
    print(f"Missing:  {len(missing)}")
    print(f"Extra:    {len(extra)}")
    print("-"*50)

    if not issues and not missing and not extra:
        print("\n✅ Layout matches perfectly")
    else:
        for t_e, p_e, elem_issues in issues:
            print(f"\n[{t_e['type']}] "
                  f"at ({t_e['col_min']},"
                  f"{t_e['row_min']}):")
            for issue in elem_issues:
                print(f"  ⚠ {issue}")

        for e in missing:
            print(f"\n[MISSING] {e['type']} "
                  f"at ({e['col_min']},"
                  f"{e['row_min']})")

        for e in extra:
            print(f"\n[EXTRA] {e['type']} "
                  f"at ({e['col_min']},"
                  f"{e['row_min']})")

    visualize(img_t, img_p,
              ok_pairs, issues,
              missing, extra)

    total = len(matches) + len(missing)
    if total > 0:
        score = len(ok_pairs) / total * 100
        print(f"\nLayout match score: {score:.1f}%")

    return issues, missing, extra

# ── visualization ────────────────────────────────────
def visualize(img_t, img_p,
              ok_pairs, issues,
              missing, extra):
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16, 12))

    ax1.imshow(cv2.cvtColor(img_t, cv2.COLOR_BGR2RGB))
    ax1.set_title("Template",
                  fontsize=14, fontweight='bold')
    ax1.axis('off')

    ax2.imshow(cv2.cvtColor(img_p, cv2.COLOR_BGR2RGB))
    ax2.set_title("Production",
                  fontsize=14, fontweight='bold')
    ax2.axis('off')

    # green — matched ok
    for t_e, p_e in ok_pairs:
        for ax, e in [(ax1, t_e), (ax2, p_e)]:
            rect = patches.Rectangle(
                (e['col_min'], e['row_min']),
                e['col_max']-e['col_min'],
                e['row_max']-e['row_min'],
                linewidth=1.5,
                edgecolor='lime',
                facecolor='none'
            )
            ax.add_patch(rect)

    # red — issues
    for t_e, p_e, elem_issues in issues:
        for ax, e in [(ax1, t_e), (ax2, p_e)]:
            rect = patches.Rectangle(
                (e['col_min'], e['row_min']),
                e['col_max']-e['col_min'],
                e['row_max']-e['row_min'],
                linewidth=2.5,
                edgecolor='red',
                facecolor='red',
                alpha=0.15
            )
            ax.add_patch(rect)
        # label only on production side
        short = elem_issues[0][:35]
        ax2.text(
            p_e['col_min'],
            p_e['row_min'] - 5,
            short,
            color='red',
            fontsize=6,
            bbox=dict(facecolor='black',
                      alpha=0.6, pad=1)
        )

    # white dashed — missing
    for e in missing:
        rect = patches.Rectangle(
            (e['col_min'], e['row_min']),
            e['col_max']-e['col_min'],
            e['row_max']-e['row_min'],
            linewidth=2,
            edgecolor='white',
            facecolor='none',
            linestyle='--'
        )
        ax1.add_patch(rect)
        ax1.text(
            e['col_min'],
            e['row_min'] - 5,
            'MISSING',
            color='white',
            fontsize=7,
            bbox=dict(facecolor='black',
                      alpha=0.7, pad=1)
        )

    # cyan — extra
    for e in extra:
        rect = patches.Rectangle(
            (e['col_min'], e['row_min']),
            e['col_max']-e['col_min'],
            e['row_max']-e['row_min'],
            linewidth=2,
            edgecolor='cyan',
            facecolor='none'
        )
        ax2.add_patch(rect)
        ax2.text(
            e['col_min'],
            e['row_min'] - 5,
            'EXTRA',
            color='cyan',
            fontsize=7,
            bbox=dict(facecolor='black',
                      alpha=0.7, pad=1)
        )

    legend_elements = [
        patches.Patch(facecolor='lime',
                      label='Matched OK'),
        patches.Patch(facecolor='red',
                      label='Visual/layout issue'),
        patches.Patch(facecolor='white',
                      label='Missing in production'),
        patches.Patch(facecolor='cyan',
                      label='Extra in production'),
    ]
    fig.legend(handles=legend_elements,
               loc='lower center',
               ncol=4,
               fontsize=10,
               framealpha=0.8)

    plt.suptitle('UI Comparison Report',
                 fontsize=16,
                 fontweight='bold')
    plt.tight_layout()
    plt.savefig('comparison_output.png',
                dpi=150,
                bbox_inches='tight')
    plt.show()
    print("Saved: comparison_output.png")

# ── run ─────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["full", "layout"],
        default="full",
        help="full=all checks, layout=structure only"
    )
    args = parser.parse_args()

    os.makedirs("compare", exist_ok=True)

    if not os.path.exists(TEMPLATE_PATH):
        print(f"Put template at: {TEMPLATE_PATH}")
        exit()
    if not os.path.exists(PRODUCTION_PATH):
        print(f"Put production at: {PRODUCTION_PATH}")
        exit()

    print("Loading SAM model...")
    sam_model = load_sam_model("mobile_sam.pt")

    if args.mode == "full":
        print("Mode: FULL comparison")
        embedding_model = load_embedding_model()
        compare(TEMPLATE_PATH, PRODUCTION_PATH,
                sam_model, embedding_model)
    else:
        print("Mode: LAYOUT ONLY")
        compare_layout_only(
            TEMPLATE_PATH, PRODUCTION_PATH,
            sam_model)