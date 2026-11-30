"""CSV backed soybean/weed training and frozen vegetation inference."""

import csv
import hashlib
import itertools
import json
import logging
import random
import subprocess
from pathlib import Path

import mlflow
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import segmentation_models_pytorch as smp
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


log = logging.getLogger(__name__)


def read_split(root, split):
    root = Path(root).resolve()
    if not (root / "COMPLETE").is_file():
        raise ValueError(f"Dataset is not marked COMPLETE: {root}")
    with (root / f"{split}.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty {split} split")
    seen = set()
    for row in rows:
        if row["split"] != split or row["scene_id"] in seen:
            raise ValueError(f"Invalid or duplicate scene in {split}: {row['scene_id']}")
        seen.add(row["scene_id"])
        for key in ("image", "mask"):
            path = Path(row[key]).resolve()
            if not path.is_file() or not path.is_relative_to(root / "scenes" / split):
                raise ValueError(f"Missing or out-of-split {key}: {path}")
    return rows


def load_scene(row):
    with Image.open(row["image"]) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    with Image.open(row["mask"]) as image:
        mask = np.asarray(image)
    if mask.ndim != 2 or mask.shape != rgb.shape[:2] or not np.isin(mask, (0, 1, 2)).all():
        raise ValueError(f"Invalid semantic mask for {row['scene_id']}")
    return rgb, mask.astype(np.uint8, copy=False)


class PatchDataset(Dataset):
    def __init__(self, rows, patch_size, patches_per_scene, weed_sample_probability):
        self.rows = rows
        self.patch_size = patch_size
        self.patches_per_scene = patches_per_scene
        self.weed_sample_probability = weed_sample_probability

    def __len__(self):
        return len(self.rows) * self.patches_per_scene

    def __getitem__(self, index):
        rgb, mask = load_scene(self.rows[index // self.patches_per_scene])
        size = self.patch_size
        height, width = mask.shape
        if min(height, width) < size:
            raise ValueError("Patch exceeds scene size")
        y = random.randrange(height - size + 1)
        x = random.randrange(width - size + 1)
        if random.random() < self.weed_sample_probability:
            weed_y, weed_x = np.nonzero(mask == 2)
            if len(weed_y):
                chosen = random.randrange(len(weed_y))
                cy, cx = int(weed_y[chosen]), int(weed_x[chosen])
                y = min(max(cy - random.randrange(size), 0), height - size)
                x = min(max(cx - random.randrange(size), 0), width - size)
        rgb = rgb[y:y + size, x:x + size]
        mask = mask[y:y + size, x:x + size]
        if random.randrange(2):
            rgb, mask = np.flip(rgb, 0), np.flip(mask, 0)
        if random.randrange(2):
            rgb, mask = np.flip(rgb, 1), np.flip(mask, 1)
        turns = random.randrange(4)
        rgb, mask = np.rot90(rgb, turns), np.rot90(mask, turns)
        target = np.where(mask == 0, 255, mask - 1).astype(np.int64)
        return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float().div_(255), torch.from_numpy(np.ascontiguousarray(target))


def make_model(architecture, encoder, classes, weights=None):
    return smp.create_model(arch=architecture, encoder_name=encoder, encoder_weights=weights, in_channels=3, classes=classes)


def load_vegetation_model(cfg, device):
    model = make_model(cfg.architecture, cfg.encoder, 1)
    state = torch.load(str(cfg.checkpoint), map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError("Vegetation checkpoint is not a state dict")
    state = {key.removeprefix("module.").removeprefix("model."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    model.requires_grad_(False)
    return model


def _starts(length, tile, overlap):
    if overlap < 0 or overlap >= tile:
        raise ValueError("Tile overlap must be between 0 and tile size")
    if length <= tile:
        return [0]
    values = list(range(0, length - tile + 1, tile - overlap))
    if values[-1] != length - tile:
        values.append(length - tile)
    return values


@torch.inference_mode()
def predict_tiled(model, rgb, device, tile_size, overlap, activation):
    height, width = rgb.shape[:2]
    tile = min(tile_size, height, width)
    ys, xs = _starts(height, tile, overlap if tile == tile_size else min(overlap, tile - 1)), _starts(width, tile, overlap if tile == tile_size else min(overlap, tile - 1))
    output = None
    count = np.zeros((height, width), dtype=np.float32)
    for y in ys:
        for x in xs:
            patch = np.ascontiguousarray(rgb[y:y + tile, x:x + tile].transpose(2, 0, 1))
            tensor = torch.from_numpy(patch).unsqueeze(0).to(device=device, dtype=torch.float32).div_(255)
            logits = model(tensor)
            probs = torch.sigmoid(logits) if activation == "sigmoid" else torch.softmax(logits, dim=1)
            probs = probs[0].float().cpu().numpy()
            if output is None:
                output = np.zeros((probs.shape[0], height, width), dtype=np.float32)
            output[:, y:y + tile, x:x + tile] += probs
            count[y:y + tile, x:x + tile] += 1
    return output / count[None]


def combine(vegetation, conditional):
    """Return soil, soybean, weed probabilities in semantic-mask order."""
    veg = vegetation[0]
    return np.stack((1 - veg, veg * conditional[0], veg * conditional[1]), axis=0)


def confusion(prediction, target):
    return np.bincount((target.astype(np.int64) * 3 + prediction.astype(np.int64)).ravel(), minlength=9).reshape(3, 3)


def metrics(matrix):
    intersection = np.diag(matrix).astype(float)
    union = matrix.sum(0) + matrix.sum(1) - intersection
    iou = np.divide(intersection, union, out=np.full(3, np.nan), where=union > 0)
    recall = np.divide(intersection, matrix.sum(1), out=np.full(3, np.nan), where=matrix.sum(1) > 0)
    return {"soil_iou": float(iou[0]), "soybean_iou": float(iou[1]), "weed_iou": float(iou[2]),
            "foreground_mean_iou": float(np.nanmean(iou[1:])), "soybean_recall": float(recall[1]),
            "weed_recall": float(recall[2]), "soybean_as_weed": int(matrix[1, 2]),
            "weed_as_soybean": int(matrix[2, 1])}


@torch.inference_mode()
def evaluate(rows, stage1, stage2, cfg, device):
    matrix = np.zeros((3, 3), dtype=np.int64)
    vegetation_tp = np.zeros(2, dtype=np.int64)
    vegetation_total = np.zeros(2, dtype=np.int64)
    for row in rows:
        rgb, target = load_scene(row)
        veg = predict_tiled(stage1, rgb, device, cfg.stage1.tile_size, cfg.stage1.overlap, "sigmoid")
        conditional = predict_tiled(stage2, rgb, device, cfg.stage2.tile_size, cfg.stage2.overlap, "softmax")
        prediction = combine(veg, conditional).argmax(0).astype(np.uint8)
        matrix += confusion(prediction, target)
        for class_id in (1, 2):
            selected = target == class_id
            vegetation_total[class_id - 1] += selected.sum()
            vegetation_tp[class_id - 1] += np.count_nonzero(veg[0][selected] >= cfg.stage1.threshold)
    result = metrics(matrix)
    result["soybean_vegetation_recall"] = float(vegetation_tp[0] / vegetation_total[0]) if vegetation_total[0] else float("nan")
    result["weed_vegetation_recall"] = float(vegetation_tp[1] / vegetation_total[1]) if vegetation_total[1] else float("nan")
    return result, matrix

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def lineage(cfg, splits):
    root = Path(cfg.dataset.root).resolve()
    result = {"stage1_checkpoint_sha256": sha256(cfg.stage1.checkpoint)}
    for split in splits:
        result[f"{split}_csv_sha256"] = sha256(root / f"{split}.csv")
    for name in ("plan.yaml", "cutout_assignments.csv", "background_assignments.csv"):
        path = root / name
        if path.exists():
            result[name.replace(".", "_") + "_sha256"] = sha256(path)
    result["git_commit"] = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    return result


def finite_metrics(values, prefix):
    return {f"{prefix}_{key}": float(value) for key, value in values.items() if np.isfinite(value)}


def train_epoch(model, loader, optimizer, device, weed_loss_weight, max_batches=None):
    model.train()
    total_loss = 0.0
    count = 0
    class_weights = torch.tensor([1.0, weed_loss_weight], dtype=torch.float32, device=device)
    batches = loader if max_batches is None else itertools.islice(loader, max_batches)
    for image, target in batches:
        image = image.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(image)
        loss_map = nn.functional.cross_entropy(logits, target, weight=class_weights,
                                               ignore_index=255, reduction="none")
        valid = target != 255
        if not valid.any():
            continue
        loss = loss_map[valid].mean()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        count += 1
    if not count:
        raise RuntimeError("No training batch contained vegetation")
    return total_loss / count


def main_impl(cfg):
    root = Path(cfg.dataset.root).resolve()
    splits = {name: read_split(root, name) for name in ("train", "val", "test")}
    if cfg.train.max_batches_per_epoch is not None and cfg.train.max_batches_per_epoch < 1:
        raise ValueError("train.max_batches_per_epoch must be positive")
    if cfg.train.max_validation_scenes is not None and cfg.train.max_validation_scenes < 1:
        raise ValueError("train.max_validation_scenes must be positive")
    validation_rows = (splits["val"] if cfg.train.max_validation_scenes is None
                       else splits["val"][:cfg.train.max_validation_scenes])
    diagnostic_run = (cfg.train.max_batches_per_epoch is not None
                      or cfg.train.max_validation_scenes is not None or cfg.train.skip_test)
    scene_ids = [row["scene_id"] for rows in splits.values() for row in rows]
    if len(set(scene_ids)) != len(scene_ids):
        raise ValueError("Scene IDs overlap across dataset splits")
    random.seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)
    torch.manual_seed(cfg.train.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.train.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(cfg.train.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    tracking_uri = str(cfg.mlflow.tracking_uri)
    if tracking_uri.startswith("sqlite:////"):
        Path("/" + tracking_uri.removeprefix("sqlite:////")).parent.mkdir(parents=True, exist_ok=True)
    if str(cfg.mlflow.artifact_location).startswith("file:///"):
        Path("/" + str(cfg.mlflow.artifact_location).removeprefix("file:///")).mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.get_experiment_by_name(cfg.mlflow.experiment)
    if experiment is None:
        mlflow.create_experiment(cfg.mlflow.experiment, artifact_location=str(cfg.mlflow.artifact_location))
    mlflow.set_experiment(cfg.mlflow.experiment)
    provenance = lineage(cfg, splits)
    stage1_hash = provenance["stage1_checkpoint_sha256"]
    with mlflow.start_run(run_name="frozen_vegetation_provenance") as vegetation_run:
        mlflow.set_tags({"run_role": "frozen_stage1", "checkpoint_sha256": stage1_hash,
                         "checkpoint_path": str(cfg.stage1.checkpoint),
                         "architecture": cfg.stage1.architecture, "encoder": cfg.stage1.encoder})
        stage1 = load_vegetation_model(cfg.stage1, device)
        vegetation_run_id = vegetation_run.info.run_id

    with mlflow.start_run(run_name=str(cfg.mlflow.run_name)) as training_run:
        mlflow.set_tags({"run_role": "conditional_stage2_training", "stage1_run_id": vegetation_run_id,
                         "dataset_root": str(root), "diagnostic_run": str(bool(diagnostic_run)).lower(),
                         **provenance})
        mlflow.log_dict(OmegaConf.to_container(cfg, resolve=True), "resolved_config.json")
        mlflow.log_params({"seed": cfg.train.seed, "architecture": cfg.stage2.architecture,
                           "encoder": cfg.stage2.encoder, "batch_size": cfg.train.batch_size,
                           "patch_size": cfg.train.patch_size, "weed_loss_weight": cfg.train.weed_loss_weight,
                           "learning_rate": cfg.train.learning_rate,
                           "epochs": cfg.train.epochs, "train_scenes": len(splits["train"]),
                           "val_scenes": len(splits["val"]), "test_scenes": len(splits["test"]),
                           "evaluated_val_scenes": len(validation_rows)})
        model = make_model(cfg.stage2.architecture, cfg.stage2.encoder, 2, cfg.stage2.encoder_weights).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.learning_rate,
                                      weight_decay=cfg.train.weight_decay)
        dataset = PatchDataset(splits["train"], cfg.train.patch_size,
                               cfg.train.patches_per_scene, cfg.train.weed_sample_probability)
        loader = DataLoader(dataset, batch_size=cfg.train.batch_size, shuffle=True,
                            num_workers=cfg.train.workers, pin_memory=device.type == "cuda")
        best = -1.0
        checkpoint_path = Path(cfg.mlflow.checkpoint_dir).resolve() / training_run.info.run_id / "best_stage2.pth"
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        for epoch in range(1, cfg.train.epochs + 1):
            loss = train_epoch(model, loader, optimizer, device, cfg.train.weed_loss_weight,
                               cfg.train.max_batches_per_epoch)
            mlflow.log_metric("train_conditional_cross_entropy", loss, step=epoch)
            log.info("Epoch %s train loss %.5f", epoch, loss)
            if epoch % cfg.train.validate_every != 0 and epoch != cfg.train.epochs:
                continue
            model.eval()
            values, matrix = evaluate(validation_rows, stage1, model, cfg, device)
            mlflow.log_metrics(finite_metrics(values, "val"), step=epoch)
            mlflow.log_dict(matrix.tolist(), f"validation_confusion/epoch_{epoch:03d}.json")
            score = values["foreground_mean_iou"]
            log.info("Epoch %s validation foreground mIoU %.5f", epoch, score)
            if np.isfinite(score) and score > best:
                best = score
                torch.save({"state_dict": model.state_dict(), "epoch": epoch,
                            "stage1_checkpoint_sha256": stage1_hash,
                            "validation_foreground_mean_iou": score}, checkpoint_path)
                mlflow.set_tag("best_epoch", epoch)
        if best < 0:
            raise RuntimeError("Validation did not produce a valid checkpoint")
        saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(saved["state_dict"], strict=True)
        model.eval()
        mlflow.log_artifact(str(checkpoint_path), artifact_path="model")
        mlflow.set_tags({"best_stage2_sha256": sha256(checkpoint_path),
                         "best_stage2_path": str(checkpoint_path)})
        training_run_id = training_run.info.run_id
        test_values = None
        if not cfg.train.skip_test:
            with mlflow.start_run(run_name="combined_test_evaluation", nested=True):
                mlflow.set_tags({"run_role": "combined_test_evaluation", "stage1_run_id": vegetation_run_id,
                                 "stage2_run_id": training_run_id, "stage1_checkpoint_sha256": stage1_hash,
                                 "stage2_checkpoint_sha256": sha256(checkpoint_path), **{
                                     key: value for key, value in provenance.items() if key.endswith("_csv_sha256")}})
                test_values, matrix = evaluate(splits["test"], stage1, model, cfg, device)
                mlflow.log_metrics(finite_metrics(test_values, "test"))
                mlflow.log_dict(matrix.tolist(), "test_confusion.json")
    print(json.dumps({"stage1_run_id": vegetation_run_id, "stage2_run_id": training_run_id,
                      "checkpoint": str(checkpoint_path), "test_metrics": test_values}, indent=2))

