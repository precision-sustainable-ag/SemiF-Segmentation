"""Crop/weed ground truth for real NPG frames: pre-labels -> CVAT -> masks.

push: create (or reuse) the CVAT project `npg_crop_weed` with mask labels crop,
weed and unsure, then one task with the frames (uploaded as quality-97 JPEGs)
and the pre-labels (a two-stage_inference.py masks/ folder: 0 background,
1 crop, 2 weed), one editable mask shape per blob and class. The task id and
frame names are saved to <state-dir>/task.json for pull.

    uv run python scripts/cvat_cropweed.py push --images data/npg_label_frames \
        --prelabels outputs/runs/.../masks --state-dir outputs/labels/npg_crop_weed_r001

pull: read every job's shapes back and write <state-dir>/masks/<frame>.png with
0 background, 1 crop, 2 weed, 255 unsure (left out of scoring). Where shapes
overlap, the one on top in CVAT wins (z_order, then drawing order), so painting
weed over a crop blob makes it weed without erasing the crop underneath.
Jobs that aren't completed are pulled too, with a warning (--completed-only skips them).

    uv run python scripts/cvat_cropweed.py pull --state-dir outputs/labels/npg_crop_weed_r001

Credentials and the organization come from conf/cvat/default.yaml (cvat.credentials_file).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.labeling.cvat_client import CvatClient  # noqa: E402
from src.labeling.cvat_masks import component_shapes, decode_mask  # noqa: E402

LABELS = [  # name, color (crop/weed match the overlays), value written by pull
    ("crop", "#2a78d6", 1),
    ("weed", "#eb6834", 2),
    ("unsure", "#9e9e9e", 255),
]


def cvat_cfg():
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=str(REPO / "conf"), version_base="1.3"):
        return compose("config").cvat


def ensure_project(client: CvatClient, name: str) -> tuple[dict, dict[str, int]]:
    project = client.find_project(name)
    if project is None:
        labels = [{"name": n, "color": c, "type": "any", "attributes": []} for n, c, _ in LABELS]
        project = client.create_project(name, labels)
        print(f"created CVAT project {name} (id {project['id']})")
    ids = client.label_ids(project["id"])
    missing = [n for n, _, _ in LABELS if n not in ids]
    if missing:
        raise SystemExit(f"CVAT project {name!r} has no {missing} label(s); add them in CVAT")
    return project, ids


def push(args):
    images = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    pre = Path(args.prelabels)
    missing = [p.stem for p in images if not (pre / f"{p.stem}.png").exists()]
    if missing:
        raise SystemExit(f"no pre-label for {len(missing)} image(s), e.g. {missing[0]}")
    state = Path(args.state_dir)
    if (state / "task.json").exists():
        raise SystemExit(f"{state / 'task.json'} exists: this round was already pushed")
    upload = state / "upload"
    upload.mkdir(parents=True, exist_ok=True)
    for p in images:  # JPEG for the upload (the client sends image/jpeg); masks don't depend on it
        cv2.imwrite(str(upload / f"{p.stem}.jpg"), cv2.imread(str(p)), [cv2.IMWRITE_JPEG_QUALITY, 97])

    ccfg = cvat_cfg()
    client = CvatClient.from_config(ccfg)
    project, ids = ensure_project(client, args.project)
    task = client.create_task(args.task_name, project["id"], args.segment_size)
    print(f"created task {args.task_name} (id {task['id']}); uploading {len(images)} images")
    client.upload_images(task["id"], [upload / f"{p.stem}.jpg" for p in images], image_quality=args.image_quality)
    meta = client.task_frames(task["id"])
    start = meta.get("start_frame", 0)
    frame_of = {Path(f["name"]).stem: start + i for i, f in enumerate(meta["frames"])}

    shapes = []
    for p in images:
        mask = cv2.imread(str(pre / f"{p.stem}.png"), cv2.IMREAD_GRAYSCALE)
        for name, _, value in LABELS[:2]:
            shapes += component_shapes(mask == value, frame_of[p.stem], ids[name], args.min_area)
    for i in range(0, len(shapes), 200):  # keep requests small
        client.add_task_annotations(task["id"], shapes[i:i + 200])
    (state / "task.json").write_text(json.dumps({
        "task_id": task["id"], "task_url": f"{client.base}/tasks/{task['id']}", "project": args.project,
        "project_id": project["id"], "prelabels": str(pre.resolve()), "images": str(Path(args.images).resolve()),
        "frames": {stem: frame for stem, frame in frame_of.items()}, "label_ids": ids,
        "n_prelabel_shapes": len(shapes)}, indent=2))
    for f in upload.iterdir():
        f.unlink()
    upload.rmdir()
    print(f"uploaded {len(shapes)} pre-label shapes; task: {client.base}/tasks/{task['id']}")


def rasterize_classes(shapes: list[dict], value_of: dict[int, int], h: int, w: int) -> np.ndarray:
    """0/1/2/255 mask; later shapes (z_order, then list order) paint over earlier ones."""
    out = np.zeros((h, w), np.uint8)
    order = sorted(range(len(shapes)), key=lambda i: (shapes[i].get("z_order", 0), i))
    for i in order:
        s = shapes[i]
        value = value_of.get(s["label_id"])
        if value is None:
            continue
        if s["type"] == "mask":
            sel = decode_mask(s["points"], h, w)
        elif s["type"] == "polygon":
            canvas = np.zeros((h, w), np.uint8)
            cv2.fillPoly(canvas, [np.round(np.asarray(s["points"]).reshape(-1, 2)).astype(np.int32)], 1)
            sel = canvas.astype(bool)
        else:
            continue
        out[sel] = value
    return out


def pull(args):
    state = Path(args.state_dir)
    info = json.loads((state / "task.json").read_text())
    client = CvatClient.from_config(cvat_cfg())
    value_of = {info["label_ids"][n]: v for n, _, v in LABELS}
    meta = client.task_frames(info["task_id"])
    start = meta.get("start_frame", 0)
    name_of = {frame: stem for stem, frame in info["frames"].items()}
    by_frame, states = {}, {}
    (state / "annotations").mkdir(parents=True, exist_ok=True)
    for job in client.task_jobs(info["task_id"]):
        frames = range(job["start_frame"], job["stop_frame"] + 1)
        for f in frames:
            states[f] = job["state"]
        if args.completed_only and job["state"] != "completed":
            continue
        ann = client.job_annotations(job["id"])
        (state / "annotations" / f"job_{job['id']}.json").write_text(json.dumps(ann))
        for s in ann.get("shapes", []):
            by_frame.setdefault(s["frame"], []).append(s)
    out = state / "masks"
    out.mkdir(exist_ok=True)
    rows = []
    for frame, stem in sorted(name_of.items()):
        if args.completed_only and states.get(frame) != "completed":
            continue
        fm = meta["frames"][frame - start]
        mask = rasterize_classes(by_frame.get(frame, []), value_of, fm["height"], fm["width"])
        cv2.imwrite(str(out / f"{stem}.png"), mask)
        rows.append({"image_id": stem, "image_path": str(Path(info["images"]) / f"{stem}.png"),
                     "mask_path": str((out / f"{stem}.png").resolve()), "job_state": states.get(frame),
                     "crop_frac": (mask == 1).mean(), "weed_frac": (mask == 2).mean(),
                     "unsure_frac": (mask == 255).mean()})
    df = pd.DataFrame(rows)
    df.to_csv(state / "manifest.csv", index=False)
    not_done = (df.job_state != "completed").sum() if len(df) else 0
    print(f"wrote {len(df)} masks to {out}" + (f" ({not_done} from jobs not yet completed)" if not_done else ""))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("push")
    p.add_argument("--images", required=True)
    p.add_argument("--prelabels", required=True, help="masks/ from two_stage_inference.py (0/1/2)")
    p.add_argument("--state-dir", required=True)
    p.add_argument("--project", default="npg_crop_weed")
    p.add_argument("--task-name", default="npg_crop_weed_r001")
    p.add_argument("--segment-size", type=int, default=5, help="frames per job")
    p.add_argument("--min-area", type=int, default=64, help="drop pre-label blobs smaller than this (px)")
    p.add_argument("--image-quality", type=int, default=95, help="quality of the chunks CVAT shows annotators")
    q = sub.add_parser("pull")
    q.add_argument("--state-dir", required=True)
    q.add_argument("--completed-only", action="store_true")
    args = ap.parse_args()
    push(args) if args.cmd == "push" else pull(args)


if __name__ == "__main__":
    main()
