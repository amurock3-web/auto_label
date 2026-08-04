import os

CLASS_MAP = {
    "Image": 0,
    "Text":  1,
    "Icon":  2,
    "Compo": 3,
    "Block": 4,
}

def convert_to_yolo(merged_elements, img_w, img_h,
                    output_path):
    lines = []
    for elem in merged_elements:
        class_id = CLASS_MAP.get(elem['type'], 3)

        col_min = elem['col_min']
        row_min = elem['row_min']
        col_max = elem['col_max']
        row_max = elem['row_max']

        center_x = ((col_min + col_max) / 2) / img_w
        center_y = ((row_min + row_max) / 2) / img_h
        width    = (col_max - col_min) / img_w
        height   = (row_max - row_min) / img_h

        if not (0 <= center_x <= 1 and
                0 <= center_y <= 1 and
                0 < width <= 1 and
                0 < height <= 1):
            continue

        lines.append(
            f"{class_id} {center_x:.6f} {center_y:.6f} "
            f"{width:.6f} {height:.6f}"
        )

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))

    print(f"  Saved YOLO label: {output_path} "
          f"({len(lines)} elements)")