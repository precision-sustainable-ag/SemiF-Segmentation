"""Hydra entry point for segmentation tasks."""

import importlib
import logging

import hydra
from omegaconf import DictConfig


log = logging.getLogger(__name__)

# Import only the selected task. The workflows have different dependencies.
TASK_REGISTRY = {
    "sync": "src.sync:main",
    "preprocess": "src.preprocess:main",
    "train": "src.train:main",
    "inference": "src.inference:main",
    "query": "src.query:main",
    "train_two_stage": "src.two_stage:main_impl",
}


@hydra.main(version_base="1.3", config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    mode = cfg.mode
    if mode not in TASK_REGISTRY:
        raise ValueError(f"Unknown task mode: {mode}")
    log.info("Starting %s", mode)
    module_name, function_name = TASK_REGISTRY[mode].split(":")
    task = getattr(importlib.import_module(module_name), function_name)
    task(cfg)


if __name__ == "__main__":
    main()
