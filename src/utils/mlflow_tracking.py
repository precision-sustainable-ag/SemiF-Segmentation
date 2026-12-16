"""MLflow run tracking for mode=train (conf/mlflow/default.yaml).

The run's version folder (train/version_<N>/: checkpoints, metrics.csv,
run_info.json) is written by the CSV logger as before. Lightning's MLFlowLogger
runs next to it and records the model and train hyperparameters and every logged
metric: training loss, validation metrics each epoch, the learning rate, and the
final validation and test of the best checkpoint. finish_mlflow_run then adds the
run's summary files and sample images, and tags where the checkpoints are.

Every project's runs go to one SQLite database, one experiment per project. Browse:
    uv run mlflow ui --backend-store-uri sqlite:///outputs/mlflow/mlflow.db
"""

from __future__ import annotations

import logging
from pathlib import Path

from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from pytorch_lightning.loggers import CSVLogger, MLFlowLogger
from pytorch_lightning.utilities import rank_zero_only

log = logging.getLogger(__name__)

SQLITE_PREFIX = "sqlite:///"
MAX_TAG_LENGTH = 5000  # MLflow rejects longer tag values


def make_mlflow_logger(cfg: DictConfig, csv_logger: CSVLogger) -> MLFlowLogger | None:
    """The MLflow logger for this run, or None when mlflow.enabled is false and on
    DDP ranks other than 0.

    The run is named after the CSV logger's version folder (version_<N>), so a run
    in the MLflow UI and its folder on disk are easy to match.

    Only rank 0 logs, and MlflowClient opens (and on first use creates) the
    database as soon as it's made, so the other ranks get no MLflow logger at all.
    rank_zero_only.rank comes from the launcher's environment (LOCAL_RANK, RANK).
    """
    mcfg = cfg.mlflow
    if not mcfg.enabled or rank_zero_only.rank != 0:
        return None
    tracking_uri = str(mcfg.tracking_uri)
    if tracking_uri.startswith(SQLITE_PREFIX):  # SQLite creates the database file, not its folder
        Path(tracking_uri.removeprefix(SQLITE_PREFIX)).parent.mkdir(parents=True, exist_ok=True)
    version_dir = Path(csv_logger.log_dir)
    return MLFlowLogger(
        experiment_name=str(mcfg.experiment),
        run_name=str(mcfg.run_name or version_dir.name),
        tracking_uri=tracking_uri,
        artifact_location=str(mcfg.artifact_location),
        tags=run_tags(cfg, version_dir),
    )


def run_tags(cfg: DictConfig, version_dir: Path) -> dict[str, str]:
    """Tags to find a run by: project, version folder, the config group options
    (config/train=soybean_v1, config/model=unet, ...), the command-line overrides,
    and mlflow.tags. MLflow adds the git commit itself (mlflow.source.git.commit)."""
    tags = {"project": str(cfg.project.name), "version_dir": str(version_dir)}
    if HydraConfig.initialized():
        hydra_cfg = HydraConfig.get()
        tags.update({f"config/{group}": str(option) for group, option in hydra_cfg.runtime.choices.items()
                     if option is not None and not group.startswith("hydra")})
        tags["overrides"] = " ".join(hydra_cfg.overrides.task)
    tags.update({str(key): str(value) for key, value in (cfg.mlflow.get("tags") or {}).items()})
    return {key: value[:MAX_TAG_LENGTH] for key, value in tags.items()}


def finish_mlflow_run(mlflow_logger: MLFlowLogger, cfg: DictConfig, version_dir, best_checkpoint_path: str,
                      val_result: list[dict]) -> None:
    """After training: copy mlflow.artifacts from the version folder into the run,
    plus the Hydra config, log the best checkpoint's validation metrics as best_*,
    and tag the checkpoint's path. Rank zero only.

    The best_* metrics matter for comparing runs: the UI's run table shows each
    metric's value at the last step, which for valid_* is the last epoch, not the
    checkpoint that was kept.

    A tracking failure is logged and never fails a finished training run.
    """
    try:
        client, run_id = mlflow_logger.experiment, mlflow_logger.run_id
        version_dir = Path(version_dir)
        for pattern in cfg.mlflow.artifacts:
            for path in sorted(version_dir.glob(pattern)):
                folder = path.relative_to(version_dir).parent.as_posix()
                if path.is_dir():
                    client.log_artifacts(run_id, str(path), artifact_path=path.relative_to(version_dir).as_posix())
                elif path.is_file():
                    client.log_artifact(run_id, str(path), artifact_path=None if folder == "." else folder)

        if HydraConfig.initialized():  # .hydra/: config.yaml (as composed), hydra.yaml, overrides.yaml
            hydra_cfg = HydraConfig.get()
            if hydra_cfg.output_subdir:
                hydra_dir = Path(hydra_cfg.runtime.output_dir) / hydra_cfg.output_subdir
                if hydra_dir.is_dir():
                    client.log_artifacts(run_id, str(hydra_dir), artifact_path="hydra")

        if val_result:
            mlflow_logger.log_metrics({f"best_{key}": float(value) for key, value in val_result[0].items()
                                       if isinstance(value, (int, float))})
        if best_checkpoint_path:
            client.set_tag(run_id, "best_checkpoint", str(best_checkpoint_path))
            if cfg.mlflow.log_checkpoint:
                client.log_artifact(run_id, str(best_checkpoint_path), artifact_path="checkpoints")
        log.info("MLflow run %s (experiment %s) in %s", run_id, cfg.mlflow.experiment, cfg.mlflow.tracking_uri)
    except Exception as e:  # noqa: BLE001 - tracking is optional; the version folder has everything
        log.warning("Could not finish the MLflow run: %s", e)

