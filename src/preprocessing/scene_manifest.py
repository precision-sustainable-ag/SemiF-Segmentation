"""scene_manifest: the training set from a synthetic scene dataset
(semif-scene-poc's datasets/<id>/scenes/{train,val,test}/<scene_id>/).

Each scene folder holds image.png and semantic_mask.png (0 = background,
1 = crop, 2 = weed, per its manifest.json class_ids) and is already assigned
to a split by the folder it's in, so this replaces build_dataset: it writes
manifest.csv in the same columns for the tile task, keeping the dataset's
splits. Scenes are not in labels.db.

all_to_train: true puts every scene (the datasets' train, val and test) in train; validation then comes
from elsewhere (e.g. real CVAT-labeled frames, scripts/real_val_from_cvat.py).
"""

import json
import logging
from pathlib import Path

import pandas as pd
from omegaconf import DictConfig

log = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")
COLUMNS = ["source", "image_id", "round", "split", "group", "image_path", "mask_path"]


def scene_rows(dataset_dir: Path, source: str, all_to_train: bool = False) -> list[dict]:
    dataset_id = dataset_dir.name
    rows = []
    for split in SPLITS:
        split_dir = dataset_dir / "scenes" / split
        if not split_dir.is_dir():
            log.warning("No %s scenes in %s", split, split_dir)
            continue
        for scene_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            manifest_path = scene_dir / "manifest.json"
            meta = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
            image = scene_dir / meta.get("image", "image.png")
            mask = scene_dir / meta.get("semantic_mask", "semantic_mask.png")
            if not (image.exists() and mask.exists()):
                log.warning("Skipped %s: missing image or semantic mask", scene_dir)
                continue
            rows.append({
                "source": source,
                "image_id": meta.get("scene_id", scene_dir.name),
                "round": dataset_id,
                "split": "train" if all_to_train else split,
                # the dataset's own split stays in the group, also when all_to_train pools it into train
                "group": f"{source}:{dataset_id}:{split}:{scene_dir.name}",
                "image_path": str(image),
                "mask_path": str(mask),
            })
    return rows


def dataset_dirs(scfg: DictConfig) -> list[Path]:
    """dataset_dirs (a list, to pool several datasets, each keeping its own
    splits) or the single dataset_dir."""
    dirs = scfg.get("dataset_dirs") or ([scfg.dataset_dir] if scfg.get("dataset_dir") else [])
    if not dirs:
        raise ValueError("Set preprocess.scene_manifest.dataset_dir or dataset_dirs")
    return [Path(d) for d in dirs]


def main(cfg: DictConfig) -> None:
    scfg = cfg.preprocess.scene_manifest
    dirs = dataset_dirs(scfg)
    rows = []
    for dataset_dir in dirs:
        found = scene_rows(dataset_dir, scfg.source, bool(scfg.get("all_to_train", False)))
        if not found:
            raise RuntimeError(f"No scenes found under {dataset_dir}/scenes")
        rows.extend(found)
    manifest = pd.DataFrame(rows, columns=COLUMNS)
    out = Path(cfg.paths.dataset_manifest)
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out, index=False)
    log.info("Wrote %d scenes from %s to %s: %s", len(manifest), [str(d) for d in dirs], out,
             manifest.groupby(["round", "split"]).size().to_dict())
