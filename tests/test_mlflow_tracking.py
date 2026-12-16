"""MLflow tracking for mode=train (src/utils/mlflow_tracking.py): the real config's
hyperparameters log without MLflow rejecting them, and a finished run has its
metrics, files and tags."""

import json
from pathlib import Path

import pytest

pytest.importorskip("mlflow")


def test_no_logger_when_disabled_or_not_rank_zero(make_cfg, tmp_path, monkeypatch):
    from pytorch_lightning.loggers import CSVLogger
    from pytorch_lightning.utilities import rank_zero_only

    from src.utils.mlflow_tracking import make_mlflow_logger

    csv = CSVLogger(tmp_path / "train", name=None)
    assert make_mlflow_logger(make_cfg("mode=train", "mlflow.enabled=false"), csv) is None
    monkeypatch.setattr(rank_zero_only, "rank", 1)  # a DDP worker: must not open the database
    assert make_mlflow_logger(make_cfg("mode=train"), csv) is None
    assert not (tmp_path / "outputs/mlflow").exists()


def test_finished_run_has_params_metrics_files_and_tags(make_cfg, tmp_path):
    from mlflow.tracking import MlflowClient
    from omegaconf import OmegaConf
    from pytorch_lightning.loggers import CSVLogger

    from src.utils.mlflow_tracking import finish_mlflow_run, make_mlflow_logger

    cfg = make_cfg("mode=train", "project.name=mlflow_test", "+mlflow.tags.purpose=test")
    csv = CSVLogger(tmp_path / "train", name=None)
    mlf = make_mlflow_logger(cfg, csv)
    version_dir = Path(csv.log_dir)

    # What SegmentationModule saves as hparams; Lightning logs them at the start of
    # fit, validate and test, so MLflow must also accept the repeats.
    hparams = {"model": OmegaConf.to_container(cfg.model, resolve=True),
               "train": OmegaConf.to_container(cfg.train, resolve=True)}
    for _ in range(3):
        mlf.log_hyperparams(hparams)
    mlf.log_metrics({"valid_dataset_iou": 0.8}, step=10)  # the kept checkpoint
    mlf.log_metrics({"valid_dataset_iou": 0.7}, step=20)  # the last epoch
    mlf.finalize("success")

    (version_dir / "sample_predictions").mkdir(parents=True)
    (version_dir / "sample_predictions/00_tile.png").write_bytes(b"png")
    (version_dir / "run_info.json").write_text(json.dumps({"valid_dataset_iou": 0.8}))
    (version_dir / "checkpoints").mkdir()
    best = version_dir / "checkpoints/best.ckpt"
    best.write_bytes(b"ckpt")
    finish_mlflow_run(mlf, cfg, version_dir, str(best), [{"valid_dataset_iou": 0.8, "epoch": 4}])

    assert (tmp_path / "outputs/mlflow/mlflow.db").is_file()
    client = MlflowClient(cfg.mlflow.tracking_uri)
    run = client.get_run(mlf.run_id)
    assert client.get_experiment(run.info.experiment_id).name == "mlflow_test"
    assert run.info.run_name == version_dir.name == "version_0"
    assert run.info.status == "FINISHED"
    assert run.data.params["model/arch_name"] == cfg.model.arch_name
    assert run.data.params["train/lr/base_lr"] == str(cfg.train.lr.base_lr)
    assert run.data.metrics["valid_dataset_iou"] == 0.7  # the UI shows the last step...
    assert run.data.metrics["best_valid_dataset_iou"] == 0.8  # ...so the kept checkpoint's is logged as best_*
    assert run.data.tags["project"] == "mlflow_test"
    assert run.data.tags["purpose"] == "test"
    assert run.data.tags["version_dir"] == str(version_dir)
    assert run.data.tags["best_checkpoint"] == str(best)

    top = {f.path for f in client.list_artifacts(run.info.run_id)}
    assert {"run_info.json", "sample_predictions"} <= top
    assert "checkpoints" not in top  # mlflow.log_checkpoint is false by default
    assert [f.path for f in client.list_artifacts(run.info.run_id, "sample_predictions")] == [
        "sample_predictions/00_tile.png"]
    assert next((tmp_path / "outputs/mlflow/artifacts").rglob("00_tile.png")).read_bytes() == b"png"
