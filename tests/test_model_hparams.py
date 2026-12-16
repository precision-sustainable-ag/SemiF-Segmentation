"""The model's saved hyperparameters must resolve outside mode=label, where
label.round (and the paths built from it) is unset."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")


def test_hparams_log_in_train_mode(make_cfg, tmp_path):
    from pytorch_lightning.loggers import CSVLogger

    from src.utils.model import SegmentationModule

    cfg = make_cfg("mode=train", "model.encoder_weights=null")
    model = SegmentationModule(cfg)
    assert set(model.hparams) == {"model", "train"}
    assert model.hparams["model"]["arch_name"] == cfg.model.arch_name
    logger = CSVLogger(tmp_path)
    logger.log_hyperparams(model.hparams)  # raised MissingMandatoryValue (label.round) before
    logger.save()
    assert (tmp_path / "lightning_logs/version_0/hparams.yaml").exists()

    # Checkpoints load with the caller's cfg, as train and inference do.
    path = tmp_path / "model.ckpt"
    torch.save({"state_dict": model.state_dict(), "hyper_parameters": dict(model.hparams),
                "pytorch-lightning_version": "2.6.0"}, path)
    loaded = SegmentationModule.load_from_checkpoint(path, cfg=cfg, weights_only=False)
    assert loaded.cfg is cfg


def test_pick_sample_tiles_mixes_vegetation_and_spreads_over_images(tmp_path):
    import cv2
    import numpy as np

    from src.train import pick_sample_tiles

    paths = []
    for image in ("A", "B", "C"):
        for k in range(6):
            mask = np.zeros((10, 10), np.uint8)
            if k < 4:
                mask[:5] = 1  # 50% vegetation
            path = tmp_path / f"semif__{image}_y0_x{k * 10}.png"
            cv2.imwrite(str(path), mask)
            paths.append(path)
    picks = pick_sample_tiles(paths, 8, seed=0)
    assert len(picks) == len(set(picks)) == 8
    vegetated = [i for i in picks if i % 6 < 4]
    assert len(vegetated) == 6 and {paths[i].stem[7] for i in vegetated} == {"A", "B", "C"}
    assert pick_sample_tiles(paths, 8, seed=0) == picks  # reproducible
    assert len(pick_sample_tiles(paths, 100, seed=0)) == 18


def test_dice_soft_bce_ignores_ignore_index_pixels():
    import torch
    from omegaconf import OmegaConf
    from src.utils.model import SegmentationModule

    cfg = OmegaConf.create({
        "model": {"arch_name": "Unet", "encoder_name": "resnet18", "encoder_weights": None, "in_channels": 3,
                  "out_classes": 1, "mode": "binary", "ignore_index": 255},
        "train": {"loss": {"name": "DiceSoftBCE", "pos_weight": 3.0}, "lr": {"base_lr": 1e-3}},
    })
    loss_fn = SegmentationModule(cfg).loss_fn
    logits = torch.full((1, 1, 4, 4), -5.0)
    logits[..., :2, :] = 5.0                                  # predicts weed on the top half
    target = torch.zeros((1, 1, 4, 4), dtype=torch.long)
    target[..., :2, :] = 1
    ignored = target.clone(); ignored[..., 2:, :] = 255       # bottom half ignored
    wrong_but_ignored = logits.clone(); wrong_but_ignored[..., 2:, :] = 5.0
    # what happens in ignored pixels must not change the loss
    assert torch.isclose(loss_fn(logits, ignored), loss_fn(wrong_but_ignored, ignored))
    assert loss_fn(wrong_but_ignored, target) > loss_fn(wrong_but_ignored, ignored)


def test_lr_schedule_spans_the_run_and_decays():
    """The schedule must last exactly the run's optimizer steps: warm up, peak, then decay to ~0."""
    import torch
    from src.utils.model import make_lr_scheduler

    epochs, steps_per_epoch = 20, 50
    total = epochs * steps_per_epoch                       # what trainer.estimated_stepping_batches returns
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.Adam([{"params": [p]}, {"params": []}], lr=1.0)
    sched = make_lr_scheduler(opt, peak_lrs=[1e-4, 1e-3], total_steps=total, max_epochs=epochs, warmup_epochs=1)
    assert sched.total_steps == total
    lrs = []
    for _ in range(total):
        lrs.append([g["lr"] for g in opt.param_groups]); opt.step(); sched.step()
    dec = [l[1] for l in lrs]
    peak_step = dec.index(max(dec))
    assert abs(max(dec) - 1e-3) < 1e-9 and abs(max(l[0] for l in lrs) - 1e-4) < 1e-10
    assert abs(peak_step - steps_per_epoch) <= 1           # peak after one warmup epoch
    assert dec[0] < 1e-4 and dec[-1] < 1e-6                 # starts low, ends near zero
