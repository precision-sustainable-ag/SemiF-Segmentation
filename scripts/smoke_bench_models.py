"""Smoke-test every run in a benchmark manifest before training, through the real training code path.

For each run (each in its own process, so one failure or OOM can't affect the next): compose the run's Hydra
config, build SegmentationModule (downloads/loads the pretrained encoder; a download failure fails the run),
then on 2 real training tiles at full size (2048) with a block of ignore pixels (255) in the target:
  forward -> finite logits of the exact shape -> loss -> backward -> finite, non-zero encoder AND decoder
  gradients -> Adam step (the module's encoder/decoder/head groups) -> 3 more timed steps.
Records status, failing stage, parameter counts, peak GPU memory, seconds per optimizer step and an epoch-time
estimate. Random-weight or random-input runs are not accuracy evidence; this checks the plumbing and cost only.

    uv run python scripts/smoke_bench_models.py --manifest conf/bench/soybean_bench_runs.yaml \
        --out outputs/bench_2026-12-09/smoke
"""
import argparse
import json
import logging
import subprocess
import sys
import time
import traceback
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
FMT = "[%(asctime)s][%(name)s][%(levelname)s] - %(message)s"
log = logging.getLogger("smoke_bench")


def run_overrides(manifest: dict, run: dict) -> list[str]:
    ov = ["mode=train", *manifest["common_overrides"], f"model={run['model']}",
          f"model.encoder_name={run['encoder']}", f"model.encoder_weights={str(run['weights']).lower()}"]
    ov += [f"model.{k}={v}" for k, v in (run.get("options") or {}).items()]
    ov += [f"train.{k}={v}" for k, v in (run.get("train") or {}).items()]
    return ov


def one(manifest_path: Path, run_id: str, n_timed: int) -> dict:
    import numpy as np
    import torch
    from hydra import compose, initialize_config_dir
    sys.path.insert(0, str(REPO))
    from src.utils.datasets import Dataset
    from src.utils.model import SegmentationModule
    from src.train import load_stats

    manifest = yaml.safe_load(manifest_path.read_text())
    run = next(r for r in manifest["runs"] if r["id"] == run_id)
    res = {"id": run_id, "model": run["model"], "encoder": run["encoder"], "weights": run["weights"],
           "options": json.dumps(run.get("options") or {}), "status": "FAIL", "stage": "config"}
    try:
        with initialize_config_dir(config_dir=str(REPO / "conf"), version_base="1.3"):
            cfg = compose("config", overrides=run_overrides(manifest, run))
        res["stage"] = "data"
        split = Path(cfg.paths.split_dir)
        mean, std = load_stats(Path(cfg.paths.project_preprocess_dir) / "data/data_stats/rgb_mean_std.json")
        ds = Dataset(split / "train" / "images", split / "train" / "masks", normalize_image=True, mean=mean, std=std)
        bs = int(cfg.train.batch_size)
        items = [ds[i] for i in range(bs)]
        x = torch.stack([torch.as_tensor(np.asarray(it[0])) for it in items]).float().cuda()
        y = torch.stack([torch.as_tensor(np.asarray(it[1])) for it in items]).long().cuda()
        if y.ndim == 4:
            y = y.squeeze(1)
        y[:, :64, :64] = 255  # CVAT "unsure" pixels must be ignored by loss and metrics
        res["input"] = f"{tuple(x.shape)}"

        res["stage"] = "construct+pretrained"
        torch.manual_seed(0)
        module = SegmentationModule(cfg).cuda().train()
        net = module.model
        count = lambda m: sum(p.numel() for p in m.parameters())
        res.update(params_total_M=round(count(net) / 1e6, 2), params_encoder_M=round(count(net.encoder) / 1e6, 2),
                   params_decoder_M=round(count(net.decoder) / 1e6, 2))
        head = list(net.segmentation_head.parameters()) if hasattr(net, "segmentation_head") else []
        opt = torch.optim.Adam([{"params": net.encoder.parameters(), "lr": module.encoder_lr},
                                {"params": net.decoder.parameters(), "lr": module.base_lr},
                                {"params": head, "lr": module.base_lr}])
        torch.cuda.reset_peak_memory_stats()

        res["stage"] = "forward"
        logits = module(x)
        want = (bs, int(cfg.train.out_classes), x.shape[-2], x.shape[-1])
        if tuple(logits.shape) != want:
            raise RuntimeError(f"logits shape {tuple(logits.shape)} != {want}")
        if not torch.isfinite(logits).all():
            raise RuntimeError("non-finite logits")
        res["stage"] = "loss"
        loss = module.loss_fn(logits, y)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss {loss.item()}")
        res["loss"] = round(loss.item(), 4)
        res["stage"] = "backward"
        loss.backward()
        for part in ("encoder", "decoder"):
            grads = [p.grad for p in getattr(net, part).parameters() if p.requires_grad]
            if not grads or any(g is None for g in grads[:1]):
                raise RuntimeError(f"no {part} gradients")
            g = [gr for gr in grads if gr is not None]
            if not all(torch.isfinite(gr).all() for gr in g):
                raise RuntimeError(f"non-finite {part} gradients")
            if sum(gr.abs().sum().item() for gr in g) == 0:
                raise RuntimeError(f"all-zero {part} gradients")
        res["stage"] = "optimizer_step"
        opt.step()
        opt.zero_grad(set_to_none=True)

        res["stage"] = "timed_steps"
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n_timed):
            module.loss_fn(module(x), y).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        step = (time.time() - t0) / n_timed
        res["sec_per_batch"] = round(step, 3)
        res["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        n_train = len(ds)
        # one epoch = n_train/bs batches; validation and data loading are not included
        res["est_min_per_epoch"] = round(n_train / bs * step / 60, 1)
        res["est_hours_20_epochs"] = round(20 * n_train / bs * step / 3600, 2)
        res["status"], res["stage"] = "PASS", "complete"
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"[:500]
        log.error("%s failed at %s:\n%s", run_id, res["stage"], traceback.format_exc())
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=REPO / "conf/bench/soybean_bench_runs.yaml")
    ap.add_argument("--out", type=Path, default=REPO / "outputs/bench_2026-12-09/smoke")
    ap.add_argument("--only", nargs="*", help="run ids (default: all)")
    ap.add_argument("--timed-steps", type=int, default=3)
    ap.add_argument("--one", help=argparse.SUPPRESS)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format=FMT)
    if a.one:
        print("RESULT " + json.dumps(one(a.manifest, a.one, a.timed_steps)), flush=True)
        return

    import pandas as pd
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = yaml.safe_load(a.manifest.read_text())
    ids = a.only or [r["id"] for r in manifest["runs"]]
    rows = []
    for rid in ids:
        logf = a.out / f"{rid}.log"
        with open(logf, "w") as f:
            p = subprocess.run([sys.executable, __file__, "--manifest", str(a.manifest), "--one", rid,
                                "--timed-steps", str(a.timed_steps)], cwd=REPO, stdout=subprocess.PIPE,
                               stderr=f, text=True)
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        r = json.loads(line[-1][7:]) if line else {"id": rid, "status": "FAIL", "stage": "process",
                                                    "error": f"exit {p.returncode}, see {logf.name}"}
        rows.append(r)
        log.info("%s | %s | %s | %s", r["status"], rid, r.get("stage"),
                 {k: r.get(k) for k in ("params_total_M", "peak_vram_gib", "sec_per_batch", "est_hours_20_epochs",
                                        "error") if r.get(k) is not None})
        pd.DataFrame(rows).to_csv(a.out / "smoke_results.csv", index=False)
    log.info("%d/%d PASS -> %s", sum(r["status"] == "PASS" for r in rows), len(rows), a.out / "smoke_results.csv")


if __name__ == "__main__":
    main()
