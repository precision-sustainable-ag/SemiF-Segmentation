"""Per-epoch snapshots + inference while a run trains.

Each time <version>/checkpoints/last.ckpt is rewritten (end of an epoch), save
its weights only, in fp16 (~1/6 the size: no optimizer state), as
<version>/epoch_snapshots/epoch=NN.ckpt, then run scripts/two_stage_inference.py
with it on --images into <out-root>/epoch_NN/. Stops when training exits.

    uv run python scripts/snapshot_and_infer.py --version-dir outputs/runs/soybean_v1_cropweed/train/version_1 \
        --images data/npg_weed_frames --out-root outputs/runs/soybean_v1_cropweed/inference/per_epoch -- \
        --veg-norm soybean_v1 --project soybean_v1_cropweed --cls-version 1
"""
import argparse, shutil, subprocess, sys, time
from pathlib import Path
import torch


def slim(src: Path, dst: Path) -> int:
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    keep = {k: ckpt[k] for k in ("epoch", "global_step", "pytorch-lightning_version", "hyper_parameters",
                                 "hparams_name") if k in ckpt}
    keep["state_dict"] = {k: v.half() if v.is_floating_point() else v for k, v in ckpt["state_dict"].items()}
    tmp = dst.with_suffix(".tmp"); torch.save(keep, tmp); tmp.rename(dst)
    return int(ckpt["epoch"])


def infer(snap: Path, epoch: int, args, extra):
    out = Path(args.out_root) / f"epoch_{epoch:02d}"
    if (out / "per_image.csv").exists():
        return
    cmd = [sys.executable, "scripts/two_stage_inference.py", "--images", args.images, "--out", str(out),
           "--cls-ckpt", str(snap.resolve())] + extra
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(f"epoch {epoch}: inference {'ok' if r.returncode == 0 else 'FAILED'} -> {out}", flush=True)
    if r.returncode:
        print(r.stderr[-2000:], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version-dir", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--also", nargs="*", default=[], help="existing checkpoints to snapshot+infer first (e.g. best.ckpt)")
    ap.add_argument("--poll", type=int, default=30)
    args, extra = ap.parse_known_args()
    extra = [e for e in extra if e != "--"]
    vdir = Path(args.version_dir); snaps = vdir / "epoch_snapshots"; snaps.mkdir(exist_ok=True)
    last = vdir / "checkpoints" / "last.ckpt"

    def handle(src: Path):
        tmp = snaps / "incoming.ckpt"; shutil.copy2(src, tmp)  # copy first: training may overwrite src
        epoch = int(torch.load(tmp, map_location="cpu", weights_only=False)["epoch"])
        snap = snaps / f"epoch={epoch:02d}.ckpt"
        if not snap.exists():
            slim(tmp, snap); print(f"epoch {epoch}: snapshot {snap} ({snap.stat().st_size / 1e6:.0f} MB)", flush=True)
        tmp.unlink()
        infer(snap, epoch, args, extra)

    for name in args.also:
        handle(vdir / "checkpoints" / name)
    seen = last.stat().st_mtime if last.exists() else 0
    if args.also:
        handle(last); seen = last.stat().st_mtime
    while True:
        training = subprocess.run(["pgrep", "-f", f"project.name={vdir.parts[-3]}"], capture_output=True).stdout.strip()
        if last.exists() and last.stat().st_mtime != seen:
            size = -1
            while size != last.stat().st_size:          # wait until the write is finished
                size = last.stat().st_size; time.sleep(5)
            seen = last.stat().st_mtime
            handle(last)
        elif not training:
            print("training process gone; done", flush=True); break
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
