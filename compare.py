import cv2
import numpy as np
import os
import easyocr
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from sam_detector import load_sam_model, detect_elements_sam
from embedding_comparator import (load_embedding_model,
                                   compare_visual)
from hungarian_matcher import hungarian_match

# ── config ──────────────────────────────────────────
TEMPLATE_PATH        = "compare/template.png"
PRODUCTION_PATH      = "compare/production.png"

SIMILARITY_THRESHOLD = 0.75
POSITION_THRESHOLD   = 0.05
SIZE_THRESHOLD       = 0.02
MAX_MATCH_COST       = 0.8
MAX_DETECT_WIDTH     = 1920  # cap resolution for SAM

# ── OCR ─────────────────────────────────────────────
reader = easyocr.Reader(['en'], gpu=False)

# ── helpers ─────────────────────────────────────────
def get_orientation(ratio):
    if ratio > 1.3:
        return "landscape"
    elif ratio < 0.77:
        return "portrait"
    else:
        return "square"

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
        e['nx'] = (e['col_min'] + e['col_max']) \
                  / 2 / img_w
        e['ny'] = (e['row_min'] + e['row_max']) \
                  / 2 / img_h
        e['nw'] = (e['col_max'] - e['col_min']) / img_w
        e['nh'] = (e['row_max'] - e['row_min']) / img_h
    return elements

def resize_for_detection(img_path,
                          max_width=MAX_DETECT_WIDTH):
    img = cv2.imread(img_path)
    if img is None:
        return img_path, 1.0, 1.0

    h, w = img.shape[:2]
    if w <= max_width:
        print(f"  No resize needed: {w}x{h}")
        return img_path, 1.0, 1.0

    scale  = max_width / w
    new_w  = max_width
    new_h  = int(h * scale)
    resized = cv2.resize(img, (new_w, new_h))

    # save resized to temp folder
    os.makedirs("temp", exist_ok=True)
    name     = os.path.basename(img_path)
    ext      = os.path.splitext(name)[1]
    stem     = os.path.splitext(name)[0]
    out_path = os.path.join("temp",
                            stem + "_resized" + ext)
    cv2.imwrite(out_path, resized)
    print(f"  Resized: {w}x{h} → {new_w}x{new_h} "
          f"(scale={scale:.2f})")
    return out_path, scale, scale

# ── check matched pair ───────────────────────────────
def check_pair(img_t, img_p,
               t_elem, p_elem,
               embedding_model=None,
               check_visual=True):
    elem_issues = []

    ratio_t   = t_elem['nw'] / t_elem['nh'] \
        if t_elem['nh'] > 0 else 1
    ratio_p   = p_elem['nw'] / p_elem['nh'] \
        if p_elem['nh'] > 0 else 1
    orient_t  = get_orientation(ratio_t)
    orient_p  = get_orientation(ratio_p)

    # ── Image: size/position/orientation only ────────
    if t_elem['type'] == 'Image':
        dx = abs(t_elem['nx'] - p_elem['nx'])
        dy = abs(t_elem['ny'] - p_elem['ny'])
        if dx > POSITION_THRESHOLD or \
           dy > POSITION_THRESHOLD:
            elem_issues.append(
                f"poster position shifted "
                f"(dx={dx:.2f}, dy={dy:.2f})")

        area_t = t_elem['nw'] * t_elem['nh']
        area_p = p_elem['nw'] * p_elem['nh']
        if abs(area_t - area_p) > SIZE_THRESHOLD:
            elem_issues.append(
                f"poster size mismatch "
                f"(diff={abs(area_t-area_p):.3f})")

        if orient_t != orient_p:
            elem_issues.append(
                f"poster orientation mismatch "
                f"(template={orient_t}, "
                f"production={orient_p})")
        elif abs(ratio_t - ratio_p) / \
             max(ratio_t, 0.01) > 0.2:
            elem_issues.append(
                f"poster aspect ratio off "
                f"(template={ratio_t:.2f}, "
                f"production={ratio_p:.2f})")
        return elem_issues

    # ── all other types: full checks ─────────────────

    # visual embedding
    if check_visual and embedding_model is not None:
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

    # position
    dx = abs(t_elem['nx'] - p_elem['nx'])
    dy = abs(t_elem['ny'] - p_elem['ny'])
    if dx > POSITION_THRESHOLD or \
       dy > POSITION_THRESHOLD:
        elem_issues.append(
            f"position shifted "
            f"(dx={dx:.2f}, dy={dy:.2f})")

    # size
    area_t = t_elem['nw'] * t_elem['nh']
    area_p = p_elem['nw'] * p_elem['nh']
    if abs(area_t - area_p) > SIZE_THRESHOLD:
        elem_issues.append(
            f"size mismatch "
            f"(diff={abs(area_t-area_p):.3f})")

    # orientation
    if orient_t != orient_p:
        elem_issues.append(
            f"orientation mismatch "
            f"(template={orient_t}, "
            f"production={orient_p})")
    elif abs(ratio_t - ratio_p) / \
         max(ratio_t, 0.01) > 0.25:
        elem_issues.append(
            f"aspect ratio off "
            f"(template={ratio_t:.2f}, "
            f"production={ratio_p:.2f})")

    # text
    if t_elem['type'] == 'Text':
        text_t = get_text(img_t, t_elem)
        text_p = get_text(img_p, p_elem)
        if text_t and text_p and \
           text_t.lower() != text_p.lower():
            elem_issues.append(
                f"text mismatch "
                f"('{text_t}' vs '{text_p}')")

    return elem_issues

# ── print report ─────────────────────────────────────
def print_report(matches, issues, ok_pairs,
                 missing, extra, mode="full"):
    print("\n" + "="*55)
    print(f"COMPARISON REPORT ({mode.upper()} MODE)")
    print("="*55)
    print(f"Total matched:   {len(matches)}")
    print(f"Issues found:    {len(issues)}")
    print(f"Clean matches:   {len(ok_pairs)}")
    print(f"Missing:         {len(missing)}")
    print(f"Extra:           {len(extra)}")
    print("-"*55)

    if not issues and not missing and not extra:
        print("\n✅ Screens match perfectly")
    else:
        for t_e, p_e, elem_issues in issues:
            ratio_t = t_e['nw'] / t_e['nh'] \
                if t_e['nh'] > 0 else 1
            ratio_p = p_e['nw'] / p_e['nh'] \
                if p_e['nh'] > 0 else 1
            print(f"\n[{t_e['type']}] "
                  f"template ({t_e['col_min']},"
                  f"{t_e['row_min']}) "
                  f"orient="
                  f"{get_orientation(ratio_t)}"
                  f"({ratio_t:.2f})")
            print(f"  → production ({p_e['col_min']},"
                  f"{p_e['row_min']}) "
                  f"orient="
                  f"{get_orientation(ratio_p)}"
                  f"({ratio_p:.2f})")
            for issue in elem_issues:
                print(f"  ⚠  {issue}")

        for e in missing:
            ratio = e['nw'] / e['nh'] \
                if e['nh'] > 0 else 1
            print(f"\n[MISSING] {e['type']} "
                  f"at ({e['col_min']},"
                  f"{e['row_min']}) "
                  f"orient={get_orientation(ratio)}")

        for e in extra:
            ratio = e['nw'] / e['nh'] \
                if e['nh'] > 0 else 1
            print(f"\n[EXTRA] {e['type']} "
                  f"at ({e['col_min']},"
                  f"{e['row_min']}) "
                  f"orient={get_orientation(ratio)}")

    total = len(matches) + len(missing)
    if total > 0:
        score = len(ok_pairs) / total * 100
        print(f"\nLayout match score: {score:.1f}%")
    print("="*55)

# ── visualization ────────────────────────────────────
def visualize(img_t, img_p,
              ok_pairs, issues,
              missing, extra,
              output_path="comparison_output.png"):
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(20, 12))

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

        label = ' | '.join(
            [i[:25] for i in elem_issues])[:60]
        ax2.text(
            p_e['col_min'],
            max(p_e['row_min'] - 5, 10),
            label,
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
            max(e['row_min'] - 5, 10),
            f"MISSING ({e['type']})",
            color='white',
            fontsize=6,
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
            max(e['row_min'] - 5, 10),
            f"EXTRA ({e['type']})",
            color='cyan',
            fontsize=6,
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
               fontsize=11,
               framealpha=0.8)

    plt.suptitle('UI Comparison Report',
                 fontsize=16,
                 fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path,
                dpi=150,
                bbox_inches='tight')
    plt.show()
    print(f"Saved: {output_path}")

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
    print(f"Template:   {w_t}x{h_t}")
    print(f"Production: {w_p}x{h_p}")

    # resize for SAM detection
    print("\nPreparing template for detection...")
    t_det_path, _, _ = resize_for_detection(
        template_path)

    print("Preparing production for detection...")
    p_det_path, _, _ = resize_for_detection(
        production_path)

    # load resized images for detection
    img_t_det = cv2.imread(t_det_path)
    img_p_det = cv2.imread(p_det_path)
    h_td, w_td = img_t_det.shape[:2]
    h_pd, w_pd = img_p_det.shape[:2]

    # detect on resized images
    print("\nDetecting elements in template...")
    elems_t, _, _ = detect_elements_sam(
        t_det_path, sam_model)

    print("\nDetecting elements in production...")
    elems_p, _, _ = detect_elements_sam(
        p_det_path, sam_model)

    # normalize using resized dimensions
    elems_t = normalize(elems_t, w_td, h_td)
    elems_p = normalize(elems_p, w_pd, h_pd)

    # scale element coords back to original
    # for cropping during visual comparison
    def scale_to_original(elements, orig_w, orig_h,
                          det_w, det_h):
        sx = orig_w / det_w
        sy = orig_h / det_h
        for e in elements:
            e['col_min_orig'] = int(e['col_min'] * sx)
            e['col_max_orig'] = int(e['col_max'] * sx)
            e['row_min_orig'] = int(e['row_min'] * sy)
            e['row_max_orig'] = int(e['row_max'] * sy)
        return elements

    elems_t = scale_to_original(
        elems_t, w_t, h_t, w_td, h_td)
    elems_p = scale_to_original(
        elems_p, w_p, h_p, w_pd, h_pd)

    print(f"\nTemplate elements:   {len(elems_t)}")
    print(f"Production elements: {len(elems_p)}")

    # Hungarian matching
    print("\nMatching with Hungarian algorithm...")
    matches, missing, extra = hungarian_match(
        elems_t, elems_p,
        max_cost=MAX_MATCH_COST)

    # compare pairs using original images
    print("\nComparing matched elements...")
    issues   = []
    ok_pairs = []

    # create element copies with orig coords
    # for visual comparison cropping
    def to_orig(e):
        ec = dict(e)
        ec['col_min'] = e.get('col_min_orig',
                               e['col_min'])
        ec['col_max'] = e.get('col_max_orig',
                               e['col_max'])
        ec['row_min'] = e.get('row_min_orig',
                               e['row_min'])
        ec['row_max'] = e.get('row_max_orig',
                               e['row_max'])
        return ec

    for t_elem, p_elem in matches:
        elem_issues = check_pair(
            img_t, img_p,
            to_orig(t_elem), to_orig(p_elem),
            embedding_model,
            check_visual=True
        )
        if elem_issues:
            issues.append(
                (t_elem, p_elem, elem_issues))
        else:
            ok_pairs.append((t_elem, p_elem))

    print_report(matches, issues, ok_pairs,
                 missing, extra, mode="full")

    # visualize on resized images for clean output
    print("\nGenerating visual report...")
    visualize(img_t_det, img_p_det,
              ok_pairs, issues,
              missing, extra,
              output_path="comparison_output.png")

    return issues, missing, extra

# ── layout only ──────────────────────────────────────
def compare_layout_only(template_path, production_path,
                        sam_model):
    print("\n=== LAYOUT-ONLY COMPARISON ===")
    print("Checking: position, size, orientation only")
    print("Ignoring: visual content\n")

    img_t = cv2.imread(template_path)
    img_p = cv2.imread(production_path)

    if img_t is None or img_p is None:
        print("Cannot read images")
        return

    h_t, w_t = img_t.shape[:2]
    h_p, w_p = img_p.shape[:2]
    print(f"Template:   {w_t}x{h_t}")
    print(f"Production: {w_p}x{h_p}")

    # resize for SAM
    print("\nPreparing template for detection...")
    t_det_path, _, _ = resize_for_detection(
        template_path)

    print("Preparing production for detection...")
    p_det_path, _, _ = resize_for_detection(
        production_path)

    img_t_det = cv2.imread(t_det_path)
    img_p_det = cv2.imread(p_det_path)
    h_td, w_td = img_t_det.shape[:2]
    h_pd, w_pd = img_p_det.shape[:2]

    print("\nDetecting elements in template...")
    elems_t, _, _ = detect_elements_sam(
        t_det_path, sam_model)

    print("\nDetecting elements in production...")
    elems_p, _, _ = detect_elements_sam(
        p_det_path, sam_model)

    elems_t = normalize(elems_t, w_td, h_td)
    elems_p = normalize(elems_p, w_pd, h_pd)

    print("\nMatching with Hungarian algorithm...")
    matches, missing, extra = hungarian_match(
        elems_t, elems_p,
        max_cost=MAX_MATCH_COST)

    issues   = []
    ok_pairs = []

    for t_elem, p_elem in matches:
        elem_issues = check_pair(
            img_t_det, img_p_det,
            t_elem, p_elem,
            embedding_model=None,
            check_visual=False
        )
        if elem_issues:
            issues.append(
                (t_elem, p_elem, elem_issues))
        else:
            ok_pairs.append((t_elem, p_elem))

    print_report(matches, issues, ok_pairs,
                 missing, extra, mode="layout")

    print("\nGenerating visual report...")
    visualize(img_t_det, img_p_det,
              ok_pairs, issues,
              missing, extra,
              output_path="layout_output.png")

    return issues, missing, extra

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