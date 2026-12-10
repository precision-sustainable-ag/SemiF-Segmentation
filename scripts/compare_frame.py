"""One frame, many models: a single comparison figure.

Each run is a block of two panels stacked vertically: the two-stage result
(crop blue, weed orange) over the weed-probability heatmap. The first block is
the image and the stage-1 vegetation mask. Blocks are laid out --cols across.

    uv run python scripts/compare_frame.py \
        --image data/npg_weed_frames_soy/SOY-204__..._bgr8.png \
        --run "Segformer 1024, epoch 8::val weed IoU 0.939::outputs/runs/.../per_epoch/epoch_08" \
        --run "..." --out compare.png

A run directory is a scripts/two_stage_inference.py output (masks/, weed_prob/,
vegetation/). Each --run is "title::subtitle::dir".
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from two_stage_inference import CLASS_RGB, HEAT_CROP, HEAT_MID, HEAT_WEED, heatmap_panel, paint  # noqa: E402

INK, INK_2, SURFACE, GRID = (11, 11, 11), (82, 81, 78), (252, 252, 251), (228, 227, 223)


def font(size, bold=False):
    path = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal"))
    return ImageFont.truetype(path, size)


def fit(text: str, start: int, width: int, bold=False):
    """Largest font size <= start at which text fits in width."""
    size = start
    while size > 8 and font(size, bold).getlength(text) > width:
        size -= 1
    return font(size, bold)


def block(top: np.ndarray, bottom: np.ndarray, title: str, subtitle: str, size: int, gap: int) -> Image.Image:
    head = int(size * 0.11)
    img = Image.new("RGB", (size, head + 2 * size + gap), SURFACE)
    d = ImageDraw.Draw(img)
    d.text((0, int(head * 0.08)), title, font=fit(title, int(size * 0.036), size, True), fill=INK)
    d.text((0, int(head * 0.55)), subtitle, font=fit(subtitle, int(size * 0.027), size), fill=INK_2)
    for i, panel in enumerate((top, bottom)):
        img.paste(Image.fromarray(cv2.resize(panel, (size, size), interpolation=cv2.INTER_AREA)),
                  (0, head + i * (size + gap)))
    return img


def legend(width: int, size: int) -> Image.Image:
    h = int(size * 0.07)
    img = Image.new("RGB", (width, h), SURFACE)
    d = ImageDraw.Draw(img)
    f = font(int(size * 0.028)); sw = int(h * 0.42); y = (h - sw) // 2; x = 0
    for name, rgb in (("crop", CLASS_RGB[1]), ("weed", CLASS_RGB[2])):
        d.rounded_rectangle((x, y, x + sw, y + sw), radius=4, fill=tuple(int(c) for c in rgb))
        d.text((x + sw + 12, y - 2), name, font=f, fill=INK_2); x += sw + 12 + int(f.getlength(name)) + 40
    d.text((x, y - 2), "Top panels: two-stage result.   Bottom panels: weed probability on vegetation", font=f, fill=INK_2)
    x += int(f.getlength("Top panels: two-stage result.   Bottom panels: weed probability on vegetation")) + 30
    bar_w = int(size * 0.6)
    t = np.linspace(0, 1, bar_w)[None, :, None]
    lo = HEAT_CROP + (HEAT_MID - HEAT_CROP) * np.clip(t * 2, 0, 1)
    hi = HEAT_MID + (HEAT_WEED - HEAT_MID) * np.clip(t * 2 - 1, 0, 1)
    bar = np.repeat(np.where(t < 0.5, lo, hi), sw, axis=0).astype(np.uint8)
    d.text((x, y - 2), "crop 0", font=f, fill=INK_2); x += int(f.getlength("crop 0")) + 12
    img.paste(Image.fromarray(bar), (x, y)); x += bar_w + 12
    d.text((x, y - 2), "1 weed", font=f, fill=INK_2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--run", action="append", required=True, help='"title::subtitle::dir"')
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=1024, help="panel side in px")
    ap.add_argument("--cols", type=int, default=4)
    args = ap.parse_args()

    stem = Path(args.image).stem
    rgb = cv2.cvtColor(cv2.imread(args.image), cv2.COLOR_BGR2RGB)
    size, gap = args.size, max(8, args.size // 80)

    runs = [r.split("::") for r in args.run]
    veg = cv2.imread(str(Path(runs[0][2]) / "vegetation" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE) >= 128
    veg_panel = rgb.copy()
    veg_panel[veg] = (0.45 * veg_panel[veg] + 0.55 * np.array([0x2f, 0x9e, 0x5b])).astype(np.uint8)
    blocks = [block(rgb, veg_panel, stem.replace("__", "  ·  "),
                    f"Image  ·  stage 1 vegetation (green, {veg.mean():.1%} of image)", size, gap)]
    for title, subtitle, d in runs:
        d = Path(d)
        mask = cv2.imread(str(d / "masks" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        prob = cv2.imread(str(d / "weed_prob" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
        v = cv2.imread(str(d / "vegetation" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE) >= 128
        weed_share = (mask == 2).sum() / max(1, (v | (mask > 0)).sum())   # of stage-1 vegetation (or weed)
        sub = f"{subtitle}  ·  weed {(mask == 2).mean():.2%} of image, {weed_share:.0%} of vegetation"
        blocks.append(block(paint(rgb, mask), heatmap_panel(rgb, prob, v), title, sub, size, gap))

    cols = min(args.cols, len(blocks)); rows = -(-len(blocks) // cols)
    bw, bh = blocks[0].size; pad = int(size * 0.04); margin = int(size * 0.05)
    lg = legend(cols * bw + (cols - 1) * pad, size)
    W = 2 * margin + cols * bw + (cols - 1) * pad
    H = 2 * margin + lg.size[1] + pad + rows * bh + (rows - 1) * pad
    canvas = Image.new("RGB", (W, H), SURFACE)
    canvas.paste(lg, (margin, margin))
    for i, b in enumerate(blocks):
        r, c = divmod(i, cols)
        canvas.paste(b, (margin + c * (bw + pad), margin + lg.size[1] + pad + r * (bh + pad)))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out, quality=92) if args.out.endswith(".jpg") else canvas.save(args.out)
    print(f"wrote {args.out} ({W} x {H})")


if __name__ == "__main__":
    main()
