"""One-off demo: show how the fixed HSV vegetation threshold works on real val images.

Faithful to `manual_notebooks/scripts/weed_masks.py`. The trained detector weights
are absent in this checkout, so the annotated tobacco boxes (YOLO labels, class 0)
are used as the detection boxes for the protection mask — exactly what the
ground-truth detections represent.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image

ROOT = Path.cwd().resolve()
if ROOT.name == "experiments":
    ROOT = ROOT.parent
DATASET = ROOT / "data/tobacco_migrated"
SPLIT = DATASET / "val.txt"
OUT = ROOT / "experiments/hsv_threshold_demo"
OUT.mkdir(parents=True, exist_ok=True)

HSV_LOWER = (35, 40, 40)
HSV_UPPER = (85, 255, 255)
TOBACCO_ID = 0
PADDING_PX = 0

BG = (0, 0, 0)
TOBACCO = (55, 115, 220)   # blue
WEED = (70, 185, 80)       # green


def read_paths():
    lines = [l.strip() for l in SPLIT.read_text().splitlines() if l.strip()]
    return [DATASET / l for l in lines]


def load_rgb(path):
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def load_truth(path):
    with Image.open(DATASET / "semantic_masks" / (path.stem + ".png")) as im:
        return np.array(im)


def load_boxes(path):
    """Normalized YOLO cx,cy,w,h -> pixel xyxy boxes (class 0 only)."""
    label = DATASET / "labels" / (path.stem + ".txt")
    boxes = []
    if not label.is_file():
        return boxes
    h, w = load_rgb(path).shape[:2]
    for line in label.read_text().splitlines():
        cls, cx, cy, bw, bh = (float(x) for x in line.split())
        if int(cls) != TOBACCO_ID:
            continue
        x1 = (cx - bw / 2) * w
        y1 = (cy - bh / 2) * h
        x2 = (cx + bw / 2) * w
        y2 = (cy + bh / 2) * h
        boxes.append((x1, y1, x2, y2))
    return boxes


def vegetation_mask(rgb, lower, upper):
    import cv2
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return cv2.inRange(hsv, lower, upper) != 0


def protection_mask(boxes, shape, padding=0):
    height, width = shape
    mask = np.zeros(shape, dtype=bool)
    for x1, y1, x2, y2 in boxes:
        left = max(0, int(np.floor(x1)) - padding)
        top = max(0, int(np.floor(y1)) - padding)
        right = min(width, int(np.ceil(x2)) + padding)
        bottom = min(height, int(np.ceil(y2)) + padding)
        mask[top:bottom, left:right] = True
    return mask


def reference_rgb(truth):
    ref = np.full((*truth.shape, 3), 128, dtype=np.uint8)
    ref[truth == 0] = BG
    ref[truth == 1] = TOBACCO
    ref[truth == 2] = WEED
    return ref


def overlay_mask(rgb, mask, color, alpha=0.5):
    out = rgb.copy().astype(np.float32)
    out[mask] = (1 - alpha) * out[mask] + alpha * np.array(color, dtype=np.float32)
    return out.astype(np.uint8)


def draw_boxes(rgb, boxes, color=(255, 60, 60), width=2):
    out = rgb.copy()
    fig, ax = plt.subplots()
    for x1, y1, x2, y2 in boxes:
        rect = mpatches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                  edgecolor=color, linewidth=width)
        ax.add_patch(rect)
    ax.imshow(out)
    ax.axis("off")
    return fig, ax


def stats(path):
    rgb = load_rgb(path)
    truth = load_truth(path)
    veg = vegetation_mask(rgb, HSV_LOWER, HSV_UPPER)
    prot = protection_mask(load_boxes(path), rgb.shape[:2], PADDING_PX)
    weeds = veg & ~prot
    total = truth.size
    return {
        "stem": path.stem,
        "veg_frac": veg.mean(),
        "weed_frac": weeds.mean(),
        "gt_weed_frac": (truth == 2).mean(),
        "gt_crop_frac": (truth == 1).mean(),
        "boxes": len(load_boxes(path)),
    }


def main():
    paths = read_paths()
    table = [stats(p) for p in paths]
    # Pick a diverse, illustrative set.
    ordered = sorted(table, key=lambda r: (-r["gt_weed_frac"], -r["veg_frac"]))
    picked_names = [r["stem"] for r in ordered[:3]] + \
                   [r["stem"] for r in ordered[-3:]]
    picked = [p for p in paths if p.stem in set(picked_names)][:6]
    picked.sort(key=lambda p: p.stem)

    # ---- Overview grid ---------------------------------------------------
    cols = ["Image + tobacco boxes", "HSV vegetation", "HSV overlay",
            "Protected weed mask"]
    fig, axes = plt.subplots(len(picked), 4, figsize=(14, 3.2 * len(picked)),
                             layout="constrained")
    fig.suptitle("Fixed HSV threshold (H 35–85, S≥40, V≥40) on val images",
                 fontsize=13)
    for r, path in enumerate(picked):
        rgb = load_rgb(path)
        truth = load_truth(path)
        veg = vegetation_mask(rgb, HSV_LOWER, HSV_UPPER)
        prot = protection_mask(load_boxes(path), rgb.shape[:2], PADDING_PX)
        weeds = veg & ~prot
        boxes = load_boxes(path)

        ax = axes[r][0]
        ax.imshow(rgb)
        for x1, y1, x2, y2 in boxes:
            ax.add_patch(mpatches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                            fill=False, edgecolor=(1.0, 0.23, 0.23),
                                            linewidth=2))
        ax.set_ylabel(path.stem, fontsize=9)

        axes[r][1].imshow(veg, cmap="gray", vmin=0, vmax=1)
        axes[r][2].imshow(overlay_mask(rgb, veg, (60, 220, 60)))
        axes[r][3].imshow(weeds, cmap="gray", vmin=0, vmax=1)

        if r == 0:
            for ax, title in zip(axes[r], cols):
                ax.set_title(title, fontsize=9)
        for ax in axes[r]:
            ax.axis("off")
    fig.savefig(OUT / "overview_grid.png", dpi=130)
    plt.close(fig)

    # ---- Threshold sensitivity on one image ------------------------------
    demo = picked[1]
    rgb = load_rgb(demo)
    import cv2
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    variants = [
        ("Narrow  H40–80", (40, 50, 50), (80, 255, 255)),
        ("Current H35–85", HSV_LOWER, HSV_UPPER),
        ("Wide    H25–95", (25, 30, 30), (95, 255, 255)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    fig.suptitle(f"HSV threshold sensitivity — {demo.stem}", fontsize=13)
    for ax, ch, title in zip(axes[0], [h, s, v],
                             ["Hue (0–179)", "Saturation", "Value"]):
        ax.imshow(ch, cmap="viridis")
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    for ax, (title, lo, hi) in zip(axes[1], variants):
        m = vegetation_mask(rgb, lo, hi)
        ax.imshow(overlay_mask(rgb, m, (60, 220, 60)))
        ax.set_title(f"{title}  ({m.mean()*100:.1f}% green)", fontsize=9)
        ax.axis("off")
    fig.savefig(OUT / "threshold_sensitivity.png", dpi=130)
    plt.close(fig)

    # ---- HSV vs ground-truth vegetation on three images -----------------
    gt_pick = [p for p in paths if p.stem in
               {"image_000179", "image_001955", "image_002335"}]
    gt_pick.sort(key=lambda p: p.stem)
    fig, axes = plt.subplots(len(gt_pick), 4, figsize=(14, 3.2 * len(gt_pick)),
                             layout="constrained")
    fig.suptitle("HSV vegetation vs ground-truth annotation", fontsize=13)
    for r, path in enumerate(gt_pick):
        rgb = load_rgb(path)
        truth = load_truth(path)
        veg = vegetation_mask(rgb, HSV_LOWER, HSV_UPPER)
        gt_veg = (truth == 1) | (truth == 2)
        error = np.zeros((*truth.shape, 3), dtype=np.uint8)
        error[veg & gt_veg] = (70, 185, 80)      # green: correct
        error[~veg & gt_veg] = (220, 50, 50)     # red: missed vegetation
        error[veg & ~gt_veg] = (230, 190, 40)    # yellow: extra green
        panels = [rgb, reference_rgb(truth), veg, error]
        titles = ["Image", "Reference (blue=crop, green=weed)",
                  "HSV vegetation", "Errors (green=ok, red=miss, yellow=extra)"]
        for ax, px, title in zip(axes[r], panels, titles):
            if px.ndim == 3:
                ax.imshow(px)
            else:
                ax.imshow(px, cmap="gray", vmin=0, vmax=1)
            if r == 0:
                ax.set_title(title, fontsize=9)
            ax.axis("off")
        axes[r][0].set_ylabel(path.stem, fontsize=9)
    fig.savefig(OUT / "hsv_vs_gt.png", dpi=130)
    plt.close(fig)

    print("Wrote:", OUT / "overview_grid.png")
    print("Wrote:", OUT / "threshold_sensitivity.png")
    print("Wrote:", OUT / "hsv_vs_gt.png")
    for r in table:
        print(f"{r['stem']}: veg={r['veg_frac']*100:5.1f}%  "
              f"weed={r['weed_frac']*100:5.1f}%  gt_weed={r['gt_weed_frac']*100:5.1f}%  "
              f"gt_crop={r['gt_crop_frac']*100:5.1f}%  boxes={r['boxes']}")


if __name__ == "__main__":
    main()
