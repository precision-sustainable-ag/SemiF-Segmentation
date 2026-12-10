"""Overlays and summary plots for predictions on a synthetic scene test split.

    uv run python scripts/scene_eval_plots.py \
        --manifest outputs/runs/soybean_v1/preprocess/data/manifest.csv \
        --pred-dir outputs/runs/soybean_v1/inference/soybean_v1_test_scenes/version_1/run_2/masks

Writes <pred-dir>/../eval/: per_scene.csv, confusion_matrix.png,
per_scene_iou.png, weed_iou_vs_weed_area.png, overlays/<scene>.png (image |
truth | prediction | errors) for every scene, and overview.png (a selection:
best, median and worst scenes by weed IoU).
"""

import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAMES = ["background", "crop", "weed"]
# Default dataviz palette: categorical slots 1-2 for the classes, critical red for errors.
CLASS_RGB = {1: (0x2a, 0x78, 0xd6), 2: (0xeb, 0x68, 0x34)}
ERROR_RGB = (0xd0, 0x3b, 0x3b)
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
})


def iou(cm: np.ndarray, k: int) -> float:
    denom = cm[k].sum() + cm[:, k].sum() - cm[k, k]
    return cm[k, k] / denom if denom else np.nan


def paint(image: np.ndarray, mask: np.ndarray, alpha=0.55) -> np.ndarray:
    out = image.copy()
    for value, rgb in CLASS_RGB.items():
        sel = mask == value
        out[sel] = ((1 - alpha) * out[sel] + alpha * np.array(rgb)).astype(np.uint8)
    return out


def error_panel(image: np.ndarray, truth: np.ndarray, pred: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    out = (0.35 * gray + 0.65 * 255).astype(np.uint8)  # faded so errors stand out
    out[truth != pred] = ERROR_RGB
    return out


def scene_figure(image, truth, pred, row, path: Path, size=768):
    panels = [image, paint(image, truth), paint(image, pred), error_panel(image, truth, pred)]
    titles = ["Image", "Ground truth", "Prediction", "Errors (red = wrong class)"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6))
    for ax, panel, title in zip(axes, panels, titles):
        ax.imshow(cv2.resize(panel, (size, size), interpolation=cv2.INTER_AREA))
        ax.set_title(title, fontsize=11, color=INK)
        ax.set_axis_off()
    handles = [plt.Rectangle((0, 0), 1, 1, color=np.array(CLASS_RGB[k]) / 255) for k in (1, 2)]
    handles.append(plt.Rectangle((0, 0), 1, 1, color=np.array(ERROR_RGB) / 255))
    fig.legend(handles, ["crop", "weed", "error"], loc="lower center", ncol=3, frameon=False)
    fig.suptitle(f"{row['image_id']}  ·  crop IoU {row['crop_iou']:.3f}  ·  weed IoU {row['weed_iou']:.3f}"
                 f"  ·  weed {row['weed_frac']:.2%} of pixels", fontsize=11, color=INK_2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    pred_dir = Path(args.pred_dir)
    out = pred_dir.parent / "eval"
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(args.manifest)
    manifest = manifest[manifest.split == args.split]

    total = np.zeros((3, 3), np.int64)
    rows, cache = [], {}
    for r in manifest.itertuples():
        truth = cv2.imread(r.mask_path, cv2.IMREAD_GRAYSCALE)
        pred = cv2.imread(str(pred_dir / f"{r.image_id}.png"), cv2.IMREAD_GRAYSCALE)
        if pred is None:
            print(f"no prediction for {r.image_id}")
            continue
        if pred.shape != truth.shape:
            pred = cv2.resize(pred, truth.shape[::-1], interpolation=cv2.INTER_NEAREST)
        cm = np.bincount(truth.ravel().astype(np.int64) * 3 + pred.ravel(), minlength=9).reshape(3, 3)
        total += cm
        rows.append({"image_id": r.image_id, "crop_iou": iou(cm, 1), "weed_iou": iou(cm, 2),
                     "crop_frac": cm[1].sum() / cm.sum(), "weed_frac": cm[2].sum() / cm.sum(),
                     "weed_pred_frac": cm[:, 2].sum() / cm.sum(), "pixel_acc": np.trace(cm) / cm.sum()})
        cache[r.image_id] = (r.image_path, r.mask_path)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_scene.csv", index=False)

    # Confusion matrix, row-normalized (fraction of each true class)
    norm = total / total.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{norm[i, j]:.1%}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else INK, fontsize=11)
    ax.set_xticks(range(3), NAMES); ax.set_yticks(range(3), NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Ground truth")
    ax.spines[:].set_visible(False)
    ious = ", ".join(f"{n} {iou(total, k):.3f}" for k, n in enumerate(NAMES))
    ax.set_title(f"Confusion matrix, {len(df)} {args.split} scenes\nIoU: {ious}", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=150); plt.close(fig)

    # Per-scene IoU distribution: one strip per class
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    rng = np.random.default_rng(0)
    for y, (col, k) in enumerate([("crop_iou", 1), ("weed_iou", 2)]):
        vals = df[col].dropna().to_numpy()
        ax.scatter(vals, y + rng.uniform(-0.18, 0.18, len(vals)), s=22, color=np.array(CLASS_RGB[k]) / 255,
                   edgecolor=SURFACE, linewidth=0.8)
        med = np.median(vals)
        ax.plot([med, med], [y - 0.3, y + 0.3], color=INK, linewidth=2)
        ax.text(med, y + 0.36, f"median {med:.2f}", ha="center", fontsize=9, color=INK_2)
    ax.set_yticks([0, 1], ["crop", "weed"]); ax.set_ylim(-0.5, 1.65)
    ax.set_xlim(-0.02, 1.02); ax.set_xlabel("IoU per scene")
    ax.grid(axis="x", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.set_title("Per-scene IoU", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "per_scene_iou.png", dpi=150); plt.close(fig)

    # Weed IoU vs how much weed is in the scene
    fig, ax = plt.subplots(figsize=(6.5, 4))
    w = df[df.weed_frac > 0]
    ax.scatter(w.weed_frac * 100, w.weed_iou, s=26, color=np.array(CLASS_RGB[2]) / 255,
               edgecolor=SURFACE, linewidth=0.8)
    ax.set_xscale("log"); ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Weed pixels in scene (% of image, log scale)"); ax.set_ylabel("Weed IoU")
    ax.grid(color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    ax.set_title("Weed IoU drops in scenes with little weed", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "weed_iou_vs_weed_area.png", dpi=150); plt.close(fig)

    # Per-scene overlays, and an overview of the best / median / worst by weed IoU
    for row in df.to_dict("records"):
        image_path, mask_path = cache[row["image_id"]]
        image = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
        truth = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        pred = cv2.imread(str(pred_dir / f"{row['image_id']}.png"), cv2.IMREAD_GRAYSCALE)
        if pred.shape != truth.shape:
            pred = cv2.resize(pred, truth.shape[::-1], interpolation=cv2.INTER_NEAREST)
        scene_figure(image, truth, pred, row, out / "overlays" / f"{row['image_id']}.png")

    ranked = df.dropna(subset=["weed_iou"]).sort_values("weed_iou")
    picks = pd.concat([ranked.tail(2), ranked.iloc[[len(ranked) // 2]], ranked.head(3)])
    sheets = [cv2.imread(str(out / "overlays" / f"{i}.png")) for i in picks.image_id]
    cv2.imwrite(str(out / "overview.png"), np.vstack(sheets))
    print(f"wrote {out}")
    print(df[["crop_iou", "weed_iou"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
