"""Two-stage crop/weed segmentation.

Stage 1, vegetation vs background: the plant_segmentor Unet (mit_b4, 1 logit)
from semifield-tools, run as it was meant to be: 1024-px tiles, 128-px overlap,
Hann-blended probabilities, threshold 0.5.
Stage 2, crop vs weed: a model trained here (SegmentationModule), either
- the crop/weed model (project soybean_v1_cropweed: one weed logit, trained with
  background ignored): weed where sigmoid >= --weed-threshold, or
- a 3-class model (background/crop/weed, e.g. soybean_v1): its background logit
  is ignored and each vegetation pixel takes the larger of crop and weed.

Output label map: 0 background, 1 crop, 2 weed (same values as the synthetic masks).

    # real images, no labels
    uv run python scripts/two_stage_inference.py --images data/npg_soy_sample --out <dir>
    # synthetic test scenes, scored against their masks
    uv run python scripts/two_stage_inference.py \
        --manifest outputs/runs/soybean_v1/preprocess/data/manifest.csv --split test --out <dir>

Stage 1's training normalization stats (rgb_mean_std.json in the WS616 project)
aren't readable from here, so --veg-norm picks a stand-in: imagenet, soybean_v1
(this project's data_stats) or none (pixels in [0, 1]); --veg-mean/--veg-std
give exact values if you have them.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from tqdm import tqdm

REPO = Path(__file__).resolve().parents[1]
VEG_CKPT = ("/mnt/thunder_storage/dash_agir/semifield-tools/models/plant_segmentor/"
            "train_unet_mitb4_v4/checkpoints/epoch=51-step=3484-val_loss=0.00.ckpt")  # best val mIoU (0.969)
SOY_STATS = REPO / "outputs/runs/soybean_v1/preprocess/data/data_stats/rgb_mean_std.json"
NORMS = {
    "imagenet": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    "none": ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
}
CLASS_RGB = {1: (0x2a, 0x78, 0xd6), 2: (0xeb, 0x68, 0x34)}  # crop blue, weed orange
# Weed-probability heatmap: diverging crop (blue) <- gray (0.5, undecided) -> weed (red)
HEAT_CROP, HEAT_MID, HEAT_WEED = np.array((0x2a, 0x78, 0xd6)), np.array((0xf0, 0xef, 0xec)), np.array((0xe3, 0x49, 0x48))


# ---------------------------------------------------------------- stage 1
def load_vegetation_model(ckpt: str, device) -> torch.nn.Module:
    state = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    model = smp.Unet("mit_b4", encoder_weights=None, in_channels=3, classes=1, activation=None)
    model.load_state_dict({k[len("model."):]: v for k, v in state.items() if k.startswith("model.")})
    return model.eval().to(device)


def tile_starts(length: int, tile: int, stride: int) -> list[int]:
    starts = list(range(0, max(length - tile, 0) + 1, stride))
    if starts[-1] + tile < length:
        starts.append(length - tile)
    return starts


@torch.no_grad()
def predict_vegetation(model, rgb: np.ndarray, mean, std, scale: float, device,
                       tile: int = 1024, overlap: int = 128, batch: int = 4) -> np.ndarray:
    """Vegetation probability (H, W) at the input's resolution."""
    h0, w0 = rgb.shape[:2]
    img = rgb if scale == 1 else cv2.resize(rgb, (round(w0 * scale), round(h0 * scale)),
                                            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    h, w = img.shape[:2]
    ph, pw = max(0, tile - h), max(0, tile - w)
    if ph or pw:
        img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
    x = (img.astype(np.float32) / 255.0 - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    x = torch.from_numpy(x.transpose(2, 0, 1)).to(device)
    H, W = x.shape[1:]
    win = torch.hann_window(tile, periodic=False, device=device)
    weight = (win[:, None] * win[None, :]).clamp_min(1e-3)
    prob = torch.zeros((H, W), device=device)
    norm = torch.zeros((H, W), device=device)
    coords = [(y, xx) for y in tile_starts(H, tile, tile - overlap) for xx in tile_starts(W, tile, tile - overlap)]
    for i in range(0, len(coords), batch):
        chunk = coords[i:i + batch]
        tiles = torch.stack([x[:, y:y + tile, xx:xx + tile] for y, xx in chunk])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p = torch.sigmoid(model(tiles).float())[:, 0]
        for (y, xx), pt in zip(chunk, p):
            prob[y:y + tile, xx:xx + tile] += pt * weight
            norm[y:y + tile, xx:xx + tile] += weight
    prob = (prob / norm)[:h, :w].cpu().numpy()
    return prob if scale == 1 else cv2.resize(prob, (w0, h0), interpolation=cv2.INTER_LINEAR)


# ---------------------------------------------------------------- stage 2
def load_class_model(project: str, version: int, ckpt_name: str, device, model_name: str = "segformer",
                     model_overrides=(), train_cfg: str | None = None):
    import sys
    sys.path.insert(0, str(REPO))
    from hydra import compose, initialize_config_dir
    from src.utils.model import SegmentationModule
    with initialize_config_dir(config_dir=str(REPO / "conf"), version_base="1.3"):
        cfg = compose("config", overrides=["mode=train", f"project.name={project}", f"preprocess={project}",
                                            f"train={train_cfg or project}", f"model={model_name}",
                                            *model_overrides])
    ckpt = Path(ckpt_name) if Path(ckpt_name).is_absolute() else \
        REPO / "outputs/runs" / project / "train" / f"version_{version}" / "checkpoints" / ckpt_name
    model = SegmentationModule.load_from_checkpoint(str(ckpt), cfg=cfg, map_location="cpu").eval().to(device)
    stats = json.loads((REPO / "outputs/runs" / project / "preprocess/data/data_stats/rgb_mean_std.json").read_text())
    epoch = torch.load(ckpt, map_location="cpu", weights_only=False)["epoch"]
    return model, stats["mean"], stats["std"], ckpt, epoch, cfg.train.class_mode


@torch.no_grad()
def predict_classes(model, rgb: np.ndarray, mean, std, device) -> np.ndarray:
    """(3, H, W) logits, whole image at once (as mode=inference does at rescale 1.0)."""
    h, w = rgb.shape[:2]
    ph, pw = (-h) % 32, (-w) % 32
    img = cv2.copyMakeBorder(rgb, 0, ph, 0, pw, cv2.BORDER_REFLECT_101) if ph or pw else rgb
    x = (img.astype(np.float32) / 255.0 - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    x = torch.from_numpy(x.transpose(2, 0, 1))[None].to(device)
    logits = model(x)
    if logits.shape[-2:] != x.shape[-2:]:
        logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return logits[0, :, :h, :w].float().cpu().numpy()


# ---------------------------------------------------------------- outputs
def paint(rgb: np.ndarray, labels: np.ndarray, alpha=0.55) -> np.ndarray:
    out = rgb.copy()
    for value, color in CLASS_RGB.items():
        sel = labels == value
        out[sel] = ((1 - alpha) * out[sel] + alpha * np.array(color)).astype(np.uint8)
    return out


def heat_colors(p: np.ndarray) -> np.ndarray:
    """(H, W) weed probability -> (H, W, 3) RGB on the diverging crop/weed scale."""
    p = p[..., None].astype(np.float32)
    low = HEAT_CROP + (HEAT_MID - HEAT_CROP) * np.clip(p * 2, 0, 1)
    high = HEAT_MID + (HEAT_WEED - HEAT_MID) * np.clip(p * 2 - 1, 0, 1)
    return np.where(p < 0.5, low, high)


def heatmap_panel(rgb: np.ndarray, weed_prob: np.ndarray, veg: np.ndarray, alpha=0.75) -> np.ndarray:
    """Weed probability on vegetation pixels, over a faded grayscale image; a color bar along the bottom."""
    gray = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB).astype(np.float32)
    out = 0.45 * gray + 0.55 * 255 * 0.15                      # faded: non-vegetation recedes
    lum = gray / 255.0
    colored = heat_colors(weed_prob) * (0.55 + 0.45 * lum)     # keep leaf texture visible
    out = np.where(veg[..., None], (1 - alpha) * gray + alpha * colored, out)
    out = np.clip(out, 0, 255).astype(np.uint8)
    h, w = out.shape[:2]; bar_h = max(12, h // 40); m = w // 20
    bar = heat_colors(np.tile(np.linspace(0, 1, w - 2 * m), (bar_h, 1))).astype(np.uint8)
    out[h - 2 * bar_h:h - bar_h, m:w - m] = bar
    return out


def confusion(truth: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.bincount(truth.ravel().astype(np.int64) * 3 + pred.ravel(), minlength=9).reshape(3, 3)


def iou(cm: np.ndarray, k: int) -> float:
    d = cm[k].sum() + cm[:, k].sum() - cm[k, k]
    return float(cm[k, k] / d) if d else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", help="folder of .jpg/.png images")
    src.add_argument("--manifest", help="manifest.csv; scores against mask_path")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-images", type=int)
    ap.add_argument("--veg-ckpt", default=VEG_CKPT)
    ap.add_argument("--veg-norm", default="imagenet", choices=["imagenet", "soybean_v1", "none"])
    ap.add_argument("--veg-mean", type=float, nargs=3)
    ap.add_argument("--veg-std", type=float, nargs=3)
    ap.add_argument("--veg-scale", type=float, default=1.0, help="resize factor before stage 1 (tiles stay 1024)")
    ap.add_argument("--cls-scale", type=float, default=1.0,
                    help="resize factor before stage 2; output is resized back. soybean_v1 synthetic plants are drawn "
                         "~0.85x real size, so 0.85 makes real plants match training")
    ap.add_argument("--veg-threshold", type=float, default=0.5)
    ap.add_argument("--project", default="soybean_v1")
    ap.add_argument("--cls-version", type=int, default=3)
    ap.add_argument("--cls-ckpt", default="best.ckpt", help="name in the version's checkpoints/, or an absolute path")
    ap.add_argument("--cls-train", help="conf/train/<name> of the stage-2 model (default: --project)")
    ap.add_argument("--single-stage", action="store_true",
                    help="weed-vs-rest model: weed comes straight from it; stage 1 is only used to draw the heatmap")
    ap.add_argument("--cls-model", default="segformer", help="conf/model/<name> the stage-2 model was trained with")
    ap.add_argument("--cls-model-override", nargs="*", default=[], help="extra Hydra overrides, e.g. model.encoder_name=resnet152")
    ap.add_argument("--weed-threshold", type=float, default=0.5, help="crop/weed (binary) stage-2 models")
    ap.add_argument("--no-overlays", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.veg_mean and args.veg_std:
        veg_mean, veg_std, veg_norm = args.veg_mean, args.veg_std, "custom"
    elif args.veg_norm == "soybean_v1":
        s = json.loads(SOY_STATS.read_text()); veg_mean, veg_std, veg_norm = s["mean"], s["std"], "soybean_v1"
    else:
        (veg_mean, veg_std), veg_norm = NORMS[args.veg_norm], args.veg_norm

    if args.images:
        paths = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        items = [{"image_id": p.stem, "image_path": str(p), "mask_path": None} for p in paths]
    else:
        man = pd.read_csv(args.manifest)
        items = man[man.split == args.split][["image_id", "image_path", "mask_path"]].to_dict("records")
    items = items[:args.max_images] if args.max_images else items

    out = Path(args.out)
    for sub in ("masks", "vegetation", "weed_prob") + (() if args.no_overlays else ("overlays",)):
        (out / sub).mkdir(parents=True, exist_ok=True)

    veg_model = load_vegetation_model(args.veg_ckpt, device)
    cls_model, cls_mean, cls_std, cls_ckpt, cls_epoch, cls_mode = load_class_model(
        args.project, args.cls_version, args.cls_ckpt, device, args.cls_model, args.cls_model_override,
        args.cls_train)
    run = {"vegetation_ckpt": args.veg_ckpt, "veg_norm": veg_norm, "veg_mean": list(veg_mean),
           "veg_std": list(veg_std), "veg_scale": args.veg_scale, "cls_scale": args.cls_scale, "veg_threshold": args.veg_threshold,
           "class_ckpt": str(cls_ckpt), "class_epoch": cls_epoch, "class_mode": cls_mode,
           "weed_threshold": args.weed_threshold if cls_mode == "binary" else None, "n_images": len(items),
           "single_stage": args.single_stage, "class_train_cfg": args.cls_train or args.project}
    (out / "run.json").write_text(json.dumps(run, indent=2))
    print(json.dumps(run, indent=2))

    rows = []
    cm_two, cm_one = np.zeros((3, 3), np.int64), np.zeros((3, 3), np.int64)
    for item in tqdm(items):
        rgb = cv2.cvtColor(cv2.imread(item["image_path"]), cv2.COLOR_BGR2RGB)
        veg_prob = predict_vegetation(veg_model, rgb, veg_mean, veg_std, args.veg_scale, device)
        veg = veg_prob >= args.veg_threshold
        if args.cls_scale != 1.0:  # match plant size in pixels to the training data, then back to full size
            small = cv2.resize(rgb, None, fx=args.cls_scale, fy=args.cls_scale, interpolation=cv2.INTER_AREA)
            logits = predict_classes(cls_model, small, cls_mean, cls_std, device)
            logits = F.interpolate(torch.from_numpy(logits)[None], size=rgb.shape[:2], mode="bilinear",
                                   align_corners=False)[0].numpy()
        else:
            logits = predict_classes(cls_model, rgb, cls_mean, cls_std, device)
        if cls_mode == "binary":  # weed probability; background was never a class
            weed_prob = 1 / (1 + np.exp(-logits[0]))
            weed = weed_prob >= args.weed_threshold
            single = np.full(veg.shape, 255, np.uint8)                   # no stand-alone prediction
        else:
            weed_prob = 1 / (1 + np.exp(-(logits[2] - logits[1])))      # softmax over crop and weed only
            weed = weed_prob > 0.5
            single = logits.argmax(0).astype(np.uint8)                   # the 3-class model on its own
        if args.single_stage:  # weed vs rest: no stage-1 gate; 0 = not weed, 2 = weed (crop is not predicted)
            final = np.where(weed, 2, 0).astype(np.uint8)
            veg = veg | weed                                             # heatmap drawn on vegetation or weed
        else:
            final = np.where(veg, 1 + weed, 0).astype(np.uint8)         # crop/weed inside stage-1 vegetation

        stem = item["image_id"]
        cv2.imwrite(str(out / "masks" / f"{stem}.png"), final)
        cv2.imwrite(str(out / "vegetation" / f"{stem}.png"), (veg_prob * 255).astype(np.uint8))
        cv2.imwrite(str(out / "weed_prob" / f"{stem}.png"), np.round(weed_prob * 255).astype(np.uint8))
        has_single = cls_mode != "binary"
        row = {"image_id": stem, "veg_frac": veg.mean(), "crop_frac": (final == 1).mean(),
               "weed_frac": (final == 2).mean(),
               "single_veg_frac": (single > 0).mean() if has_single else np.nan,
               "single_weed_frac": (single == 2).mean() if has_single else np.nan}
        if item["mask_path"]:
            truth = cv2.imread(item["mask_path"], cv2.IMREAD_GRAYSCALE)
            c2 = confusion(truth, final); cm_two += c2
            c1 = confusion(truth, single) if has_single else np.zeros((3, 3), np.int64); cm_one += c1
            tv, pv, sv = truth > 0, veg, single > 0
            # crop/weed within true vegetation only: how well stage 2 separates them, independent of stage 1
            tc, tw = truth == 1, truth == 2
            row.update({"veg_iou": (tv & pv).sum() / max((tv | pv).sum(), 1),
                        "weed_recall_in_veg": (tw & weed).sum() / max(tw.sum(), 1),
                        "weed_precision_in_veg": (tw & weed).sum() / max(((tc | tw) & weed).sum(), 1),
                        "single_veg_iou": (tv & sv).sum() / max((tv | sv).sum(), 1) if has_single else np.nan,
                        "crop_iou": iou(c2, 1), "weed_iou": iou(c2, 2),
                        "single_crop_iou": iou(c1, 1), "single_weed_iou": iou(c1, 2)})
        rows.append(row)

        if not args.no_overlays:
            panels = [rgb, paint(rgb, (veg * 1).astype(np.uint8))] + ([paint(rgb, single)] if has_single else []) + [paint(rgb, final), heatmap_panel(rgb, weed_prob, veg)]
            titles = (["image", "stage 1: vegetation"] + (["3-class model alone"] if has_single else [])
                      + ["two-stage", "weed probability (crop 0 - 1 weed)"])
            if item["mask_path"]:
                panels.insert(1, paint(rgb, truth)); titles.insert(1, "ground truth")
            cells = []
            for p, t in zip(panels, titles):
                c = cv2.resize(p, (640, 640), interpolation=cv2.INTER_AREA)
                cv2.putText(c, t, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
                cells.append(c)
            cv2.imwrite(str(out / "overlays" / f"{stem}.jpg"), cv2.cvtColor(np.hstack(cells), cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])

    df = pd.DataFrame(rows)
    df.to_csv(out / "per_image.csv", index=False)
    if cm_two.sum():
        summary = {}
        for name, cm in (("two_stage", cm_two), ("single_3class", cm_one)):
            if not cm.sum():
                continue
            veg_i = cm[1:, 1:].sum() / (cm[1:, :].sum() + cm[:, 1:].sum() - cm[1:, 1:].sum())
            summary[name] = {"vegetation_iou": round(float(veg_i), 4),
                             **{f"{n}_iou": round(iou(cm, k), 4) for k, n in enumerate(["background", "crop", "weed"])}}
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
    else:
        print(df[["veg_frac", "crop_frac", "weed_frac", "single_veg_frac", "single_weed_frac"]].describe().round(3))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
