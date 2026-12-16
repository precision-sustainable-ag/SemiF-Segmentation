"""Real validation set from CVAT-labeled NPG frames: pull each task (scripts/cvat_cropweed.py pull) and write
<split_dir>/val/{images,masks}/ in the tile layout training reads (JPEG 95 images, PNG masks:
0 background, 1 crop, 2 weed, 255 unsure, which training ignores with model.ignore_index=255).

    uv run python scripts/real_val_from_cvat.py --out outputs/runs/soybean_bench/preprocess/data/tiles_2048px_scale1.0/val \
        --state-dirs outputs/labels/npg_soybean_weeds_r001/regular_01 outputs/labels/npg_soybean_weeds_r001/hard_01

Replaces any existing val/ there (it only holds these generated copies). Writes val/val_frames.csv
(frame, task, job state, class fractions). Frames from jobs that aren't completed are included with a
warning unless --completed-only.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state-dirs", nargs="+", required=True, help="cvat_cropweed.py state dirs (one per task)")
    ap.add_argument("--out", required=True, help="the training split dir's val/ folder")
    ap.add_argument("--completed-only", action="store_true")
    ap.add_argument("--no-pull", action="store_true", help="use the masks already pulled")
    a = ap.parse_args()

    out = Path(a.out)
    if out.name != "val":
        raise SystemExit(f"--out must be a val/ folder, got {out}")
    rows = []
    for sd in map(Path, a.state_dirs):
        if not (sd / "task.json").exists():
            raise SystemExit(f"{sd}/task.json not found")
        if not a.no_pull:
            cmd = [sys.executable, str(REPO / "scripts/cvat_cropweed.py"), "pull", "--state-dir", str(sd)]
            if a.completed_only:
                cmd.append("--completed-only")
            subprocess.run(cmd, check=True, cwd=REPO)
        m = pd.read_csv(sd / "manifest.csv")
        m["task"] = json.loads((sd / "task.json").read_text())["task_id"]
        m["state_dir"] = str(sd)
        rows.append(m)
    df = pd.concat(rows, ignore_index=True)
    if df.image_id.duplicated().any():
        raise SystemExit(f"frames in more than one task: {df.image_id[df.image_id.duplicated()].tolist()}")

    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    (out / "masks").mkdir()
    for r in df.itertuples():
        img = cv2.imread(r.image_path)
        mask = cv2.imread(r.mask_path, cv2.IMREAD_UNCHANGED)
        if img is None or mask is None or img.shape[:2] != mask.shape[:2]:
            raise SystemExit(f"{r.image_id}: unreadable image/mask or size mismatch")
        cv2.imwrite(str(out / "images" / f"{r.image_id}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(out / "masks" / f"{r.image_id}.png"), mask)
    df.drop(columns=["mask_path"]).to_csv(out / "val_frames.csv", index=False)
    not_done = int((df.job_state != "completed").sum())
    print(f"{len(df)} real validation frames from {len(a.state_dirs)} task(s) -> {out}"
          + (f"; WARNING {not_done} from jobs not completed" if not_done else ""))
    print(df.groupby("task")[["crop_frac", "weed_frac", "unsure_frac"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
