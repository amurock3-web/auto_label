import cv2
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def visualize_labels(img_path, label_path, classes):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_h, img_w = img.shape[:2]

    fig, ax = plt.subplots(1, figsize=(8, 14))
    ax.imshow(img)

    colors = {
        'Image': 'red',
        'Text':  'green',
        'Icon':  'blue',
        'Compo': 'orange',
        'Block': 'purple'
    }

    if not os.path.exists(label_path):
        print(f"No label file: {label_path}")
        plt.show()
        return

    with open(label_path) as f:
        lines = f.readlines()

    print(f"Image: {img_path}")
    print(f"Total elements: {len(lines)}")
    print("---")

    counts = {}
    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            continue

        class_id = int(parts[0])
        cx = float(parts[1]) * img_w
        cy = float(parts[2]) * img_h
        w  = float(parts[3]) * img_w
        h  = float(parts[4]) * img_h

        x = cx - w / 2
        y = cy - h / 2

        class_name = classes[class_id] \
            if class_id < len(classes) else 'Unknown'
        color = colors.get(class_name, 'white')

        counts[class_name] = counts.get(class_name, 0) + 1

        rect = patches.Rectangle(
            (x, y), w, h,
            linewidth=2,
            edgecolor=color,
            facecolor='none'
        )
        ax.add_patch(rect)
        ax.text(x, y - 2, class_name,
                color=color, fontsize=7,
                bbox=dict(facecolor='black',
                          alpha=0.5, pad=1))

    print("Element counts:")
    for cls, count in counts.items():
        print(f"  {cls}: {count}")

    plt.title(f"Detected: {len(lines)} elements")
    plt.axis('off')
    plt.tight_layout()
    plt.savefig("verification_output.png",
                dpi=150, bbox_inches='tight')
    plt.show()
    print("\nSaved: verification_output.png")

# ── run ──────────────────────────────
classes = ['Image', 'Text', 'Icon', 'Compo', 'Block']

img_name = "ss1"
img_path = f"screenshots/{img_name}.png"
label_path = f"labels/{img_name}.txt"

visualize_labels(img_path, label_path, classes)