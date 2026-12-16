import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytorch_lightning as pl
import segmentation_models_pytorch as smp
import segmentation_models_pytorch.losses as smp_losses
import torch
import torch.nn.functional as F
from matplotlib.ticker import MaxNLocator
from omegaconf import OmegaConf

from src.utils.seg_metrics import DetailMetricsConfig, detail_metrics

log = logging.getLogger(__name__)


def deterministic_get_stats(pred: torch.Tensor, target: torch.Tensor, mode: str, num_classes: int = 2, ignore_index: int = None):
    """
    Deterministic replacement for smp.metrics.get_stats using torch.bincount instead of torch.histc.
    Returns correct shape (batch_size, num_classes) for compatibility with iou_score.
    """
    batch_size = pred.shape[0]

    if mode == "binary":
        pred = pred.view(batch_size, -1)
        target = target.view(batch_size, -1)

        if ignore_index is not None:
            mask = target != ignore_index
        else:
            mask = torch.ones_like(target, dtype=torch.bool)
 
        tp = []
        fp = []
        fn = []
        tn = []

        for i in range(batch_size):
            p = pred[i][mask[i]]
            t = target[i][mask[i]]

            # For class 0 (background) and class 1 (object)
            for c in [0, 1]:
                tp.append(((p == c) & (t == c)).sum())
                fp.append(((p == c) & (t != c)).sum())
                fn.append(((p != c) & (t == c)).sum())
                tn.append(((p != c) & (t != c)).sum())
        
         # Reshape to (batch_size, 2)
        tp = torch.tensor(tp, dtype=torch.float32).view(batch_size, 2)
        fp = torch.tensor(fp, dtype=torch.float32).view(batch_size, 2)
        fn = torch.tensor(fn, dtype=torch.float32).view(batch_size, 2)
        tn = torch.tensor(tn, dtype=torch.float32).view(batch_size, 2)


    elif mode == "multiclass":
        tp = []
        fp = []
        fn = []
        tn = []  # TN stays zero-filled in multiclass for IoU

        for i in range(batch_size):
            pred_i = pred[i].view(-1)
            target_i = target[i].view(-1)

            if ignore_index is not None:
                mask = target_i != ignore_index
                pred_i = pred_i[mask]
                target_i = target_i[mask]

            matched = pred_i[target_i == pred_i]
            tp_i = torch.bincount(matched, minlength=num_classes)

            fp_i = torch.bincount(pred_i[target_i != pred_i], minlength=num_classes)
            fn_i = torch.bincount(target_i[target_i != pred_i], minlength=num_classes)

            tn_i = torch.zeros_like(tp_i)  # TN is often unused for multiclass IoU

            tp.append(tp_i)
            fp.append(fp_i)
            fn.append(fn_i)
            tn.append(tn_i)

        tp = torch.stack(tp, dim=0)  # Shape: (batch_size, num_classes)
        fp = torch.stack(fp, dim=0)
        fn = torch.stack(fn, dim=0)
        tn = torch.stack(tn, dim=0)

    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return tp, fp, fn, tn

# Monkey patch SMP metrics
smp.metrics.get_stats = deterministic_get_stats

class FastBoundaryLoss(torch.nn.Module):
    def __init__(self, dilation_ratio=0.02):
        super().__init__()
        self.dilation_ratio = dilation_ratio

    def forward(self, logits, targets):
        # probs = torch.sigmoid(logits)
        assert torch.all(torch.isfinite(logits)), "Logits contain NaN or Inf!"
        assert targets.min() >= 0 and targets.max() <= 1, "Target mask values are invalid!"
        probs = torch.sigmoid(torch.clamp(logits, -10, 10))

        batch_size, _, height, width = probs.shape

        targets = targets.float()

        # Compute soft "edge strength" via gradients
        grad_targets_x = F.pad(targets[:, :, 1:, :] - targets[:, :, :-1, :], (0, 0, 0, 1))
        grad_targets_y = F.pad(targets[:, :, :, 1:] - targets[:, :, :, :-1], (0, 1, 0, 0))

        grad_probs_x = F.pad(probs[:, :, 1:, :] - probs[:, :, :-1, :], (0, 0, 0, 1))
        grad_probs_y = F.pad(probs[:, :, :, 1:] - probs[:, :, :, :-1], (0, 1, 0, 0))

        edge_targets = (grad_targets_x**2 + grad_targets_y**2 + 1e-4).sqrt()
        edge_probs = (grad_probs_x**2 + grad_probs_y**2 + 1e-4).sqrt()
        

        # Use soft edge overlap
        intersection = (edge_targets * edge_probs).sum(dim=(1,2,3))
        union = (edge_targets + edge_probs).sum(dim=(1,2,3))

        boundary_dice = (2. * intersection) / (union + 1e-4)

        return 1 - boundary_dice.mean()

class DiceWithBoundaryLoss(torch.nn.Module):
    def __init__(self, boundary_weight=0.2):
        super().__init__()
        self.dice_loss = smp.losses.DiceLoss(mode="binary", from_logits=True)
        self.boundary_loss = FastBoundaryLoss()
        self.boundary_weight = boundary_weight

    def forward(self, logits, targets):
        dice = self.dice_loss(logits, targets)
        boundary = self.boundary_loss(logits, targets)
        loss = (1 - self.boundary_weight) * dice + self.boundary_weight * boundary
        assert torch.isfinite(loss).all(), "Loss is NaN or Inf!"
        return loss


class DiceBCELoss(torch.nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        # BCE Loss (built-in from_logits)
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets.float())

        # Dice Loss (manual)
        probs = torch.sigmoid(logits)
        probs = probs.view(-1)
        targets = targets.view(-1)

        intersection = (probs * targets).sum()
        dice_loss = 1 - (2. * intersection + self.smooth) / (probs.sum() + targets.sum() + self.smooth)

        return 0.5 * bce_loss + 0.5 * dice_loss


class DiceFocalLoss(torch.nn.Module):
    def __init__(self, mode="binary", dice_weight=0.5, focal_weight=0.5):
        super().__init__()
        self.mode = mode
        self.dice_loss = smp_losses.DiceLoss(mode=mode, from_logits=True)  # <- KEEP from_logits
        self.focal_loss = smp_losses.FocalLoss(mode=mode)  # <- REMOVE from_logits here
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight

    def forward(self, logits, targets):
        dice = self.dice_loss(logits, targets)
        focal = self.focal_loss(logits, targets)
        return self.dice_weight * dice + self.focal_weight * focal

    
def detail_metrics_config(cfg) -> DetailMetricsConfig:
    """Settings for the boundary / thin-structure metrics (on foreground vs
    background, also for multiclass), from train.detail_metrics."""
    settings = cfg.train.get("detail_metrics")
    return DetailMetricsConfig(**(OmegaConf.to_container(settings) if settings else {}))


class SemanticMetricsMixin:
    """Epoch-level semantic metrics, plots and saving shared by the Lightning
    modules. The module's steps append dicts with "tp", "fp", "fn", "tn"
    (smp.metrics.get_stats) and, optionally, "detail" ({name: (B,) tensor},
    src.utils.seg_metrics) to self.<stage>_step_outputs."""

    def shared_epoch_end(self, outputs, stage):
        if not outputs:  # e.g. training steps of models that only return losses
            return
        tp = torch.cat([x["tp"] for x in outputs])
        fp = torch.cat([x["fp"] for x in outputs])
        fn = torch.cat([x["fn"] for x in outputs])
        tn = torch.cat([x["tn"] for x in outputs])

        per_image_iou = smp.metrics.iou_score(tp, fp, fn, tn, reduction="micro-imagewise")
        dataset_iou = smp.metrics.iou_score(tp, fp, fn, tn, reduction="micro")

        if self.mode == "binary":
            class_iou = self.compute_classwise_iou(tp, fp, fn, tn)
            object_iou = class_iou[1]
            background_iou = class_iou[0]
            self.log(f"{stage}_background_iou", background_iou, on_epoch=True, prog_bar=False)
            self.log(f"{stage}_object_iou", object_iou, on_epoch=True, prog_bar=True)

        elif self.mode == "multiclass":
            # Compute per-class IoU for multiclass
            class_iou = self.compute_classwise_iou(tp, fp, fn, tn)
            for idx, iou in enumerate(class_iou):
                self.log(f"{stage}_class_{idx}_iou", iou.item(), on_epoch=True, prog_bar=False)
            # foreground macro IoU: mean over the non-background classes (crop, weed), so background
            # can't dominate checkpoint selection the way it does in dataset_iou
            self.log(f"{stage}_fg_macro_iou", class_iou[1:].mean().item(), on_epoch=True, prog_bar=True)

        self.log(f"{stage}_per_image_iou", per_image_iou, on_epoch=True, prog_bar=False)
        self.log(f"{stage}_dataset_iou", dataset_iou, on_epoch=True, prog_bar=True)

        if all("detail" in x for x in outputs):
            for name in outputs[0]["detail"]:
                values = torch.cat([x["detail"][name] for x in outputs])
                self.log(f"{stage}_{name}", values.nanmean(), on_epoch=True, prog_bar=False)

    def on_train_epoch_end(self):
        self.shared_epoch_end(self.training_step_outputs, "train")
        self.plot_train_val_metrics()
        # Clear the training step outputs
        self.training_step_outputs.clear()

    def on_validation_epoch_end(self):
        self.shared_epoch_end(self.validation_step_outputs, "valid")
        self.validation_step_outputs.clear()

    def on_test_epoch_end(self):
        self.shared_epoch_end(self.test_step_outputs, "test")
        self.test_step_outputs.clear()

    def save_model(self, save_dir: Path, save_name: str):
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.state_dict(), "arch": self.model.__class__.__name__}, save_dir / f"{save_name}.pth")

    def compute_classwise_iou(self, tp: torch.Tensor, fp: torch.Tensor, fn: torch.Tensor, tn: torch.Tensor):
        """
        Compute per-class IoU from aggregated tp, fp, fn.

        Args:
            tp (torch.Tensor): Shape (N, C)
            fp (torch.Tensor): Shape (N, C)
            fn (torch.Tensor): Shape (N, C)
            tn (torch.Tensor): Shape (N, C)

        Returns:
            torch.Tensor: Class-wise IoU, shape (C,)
        """
        tp_total = tp.sum(dim=0)
        fp_total = fp.sum(dim=0)
        fn_total = fn.sum(dim=0)

        class_iou = tp_total / (tp_total + fp_total + fn_total + 1e-7)

        return class_iou

    def plot_train_val_metrics(self):
        """
        Plots training and validation metrics (e.g., loss, IoU) from metrics CSV file.
        Handles binary and multiclass metrics dynamically.
        """
        metrics_file = Path(self.logger.log_dir, "metrics.csv")
        if not metrics_file.exists():
            log.warning("No metrics file found.")
            return

        metrics_df = pd.read_csv(metrics_file)
        if metrics_df.empty:
            log.warning("No metrics to plot.")
            return

        metrics = list(metrics_df.columns)

        fig, axs = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

        # === Plot Loss Metrics ===
        for metric in metrics:
            if "loss" in metric:
                df = metrics_df.dropna(subset=[metric])
                if "train" in metric:
                    axs[0].plot(df["epoch"], df[metric], label=f"Train {metric.split('_')[-1]}", marker="o")
                elif "valid" in metric:
                    axs[0].plot(df["epoch"], df[metric], label=f"Valid {metric.split('_')[-1]}", marker="s")

        axs[0].set_title("Loss")
        axs[0].set_ylabel("Loss")
        axs[0].legend(loc="upper right")
        axs[0].grid(True)

        # === Plot IoU Metrics ===
        # Predefine some common colors
        base_colors = [
            "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
            "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"
        ]

        color_idx = 0
        for metric in metrics:
            if "iou" in metric:
                df = metrics_df.dropna(subset=[metric])
                if "train" in metric:
                    color = base_colors[color_idx % len(base_colors)]
                    axs[1].plot(df["epoch"], df[metric], label=f"Train {metric.replace('train_', '').replace('_', ' ')}", marker="o", color=color)
                    color_idx += 1
                elif "valid" in metric:
                    color = base_colors[color_idx % len(base_colors)]
                    axs[1].plot(df["epoch"], df[metric], label=f"Valid {metric.replace('valid_', '').replace('_', ' ')}", marker="s", color=color)
                    color_idx += 1

        axs[1].set_title("IoU")
        axs[1].set_xlabel("Epoch")
        axs[1].set_ylabel("IoU")
        axs[1].legend(loc="best", fontsize='small')
        axs[1].grid(True)
        axs[1].xaxis.set_major_locator(MaxNLocator(integer=True))

        plt.tight_layout()
        output_file = Path(self.logger.log_dir, "metrics.png")
        plt.savefig(output_file)
        print(f"Plot saved to {output_file}")
        plt.close()


# Architecture-specific constructor options, read from cfg.model when present (SMP 0.6 signatures).
# Only these are passed, each only to its own architecture; anything else in cfg.model is ours, not SMP's.
COMMON_MODEL_OPTIONS = ("encoder_depth",)
ARCH_MODEL_OPTIONS = {
    "Segformer": ("decoder_segmentation_channels", "upsampling"),
    "Unet": ("decoder_channels", "decoder_use_norm", "decoder_attention_type", "decoder_interpolation"),
    "UnetPlusPlus": ("decoder_channels", "decoder_use_norm", "decoder_attention_type", "decoder_interpolation"),
    "DeepLabV3Plus": ("encoder_output_stride", "decoder_channels", "decoder_atrous_rates", "decoder_aspp_separable",
                      "decoder_aspp_dropout", "upsampling"),
    "DPT": ("encoder_output_indices", "decoder_readout", "decoder_intermediate_channels", "decoder_fusion_channels"),
}
# Passed through to the encoder (timm), for encoders that need the input size: ViT (DPT), Swin.
ENCODER_OPTIONS = ("img_size",)


def normalize_encoder_weights(encoder_name: str, weights):
    """Native SMP encoders take a weight name ("imagenet", ...) or None; tu- (timm) encoders take True
    (the checkpoint named by the full tagged encoder name) or None. Legacy strings are mapped for tu- only."""
    if weights is None or (isinstance(weights, str) and weights.strip().lower() in ("none", "null", "")):
        return None
    if encoder_name.startswith("tu-"):
        if weights is True or (isinstance(weights, str) and weights.strip().lower() in ("true", "imagenet")):
            return True
        raise ValueError(f"tu- encoder {encoder_name}: encoder_weights must be true or null, got {weights!r}")
    if weights is True:
        raise ValueError(f"native encoder {encoder_name}: encoder_weights must be a weight name such as "
                         f"'imagenet', or null; got True")
    return weights


def model_options(model_cfg) -> dict:
    """The constructor options for cfg.model's architecture (see ARCH_MODEL_OPTIONS); lists become tuples."""
    arch = model_cfg.arch_name
    if arch not in ARCH_MODEL_OPTIONS:
        raise ValueError(f"Unsupported arch_name {arch!r}; supported: {sorted(ARCH_MODEL_OPTIONS)}")
    opts = {}
    for key in COMMON_MODEL_OPTIONS + ARCH_MODEL_OPTIONS[arch] + ENCODER_OPTIONS:
        value = model_cfg.get(key)
        if value is not None:
            value = OmegaConf.to_container(value) if OmegaConf.is_config(value) else value
            opts[key] = tuple(value) if isinstance(value, list) else value
    return opts


def build_smp_model(model_cfg, classes: int, **extra):
    """smp.create_model from cfg.model: arch, encoder, normalized weights and the arch's own options.
    A pretrained-weight download failure raises; there is no fallback to random weights."""
    weights = normalize_encoder_weights(model_cfg.encoder_name, model_cfg.encoder_weights)
    opts = {**model_options(model_cfg), **extra}
    log.info("Building %s with %s (weights %r), options %s", model_cfg.arch_name, model_cfg.encoder_name, weights, opts)
    return smp.create_model(model_cfg.arch_name, encoder_name=model_cfg.encoder_name, encoder_weights=weights,
                            in_channels=model_cfg.in_channels, classes=classes, **opts)


def make_lr_scheduler(optimizer, peak_lrs, total_steps: int, max_epochs: int, warmup_epochs: float = 1):
    """One-cycle schedule over the actual run: warm up from peak/25 to the peak in warmup_epochs,
    then cosine-decay to ~peak/2.5e5 at the last step.

    total_steps is Lightning's trainer.estimated_stepping_batches: optimizer steps for the WHOLE fit.
    (It used to be passed as steps_per_epoch, together with epochs=max_epochs, which planned the
    schedule max_epochs times too long: the learning rate only ever crept up and never decayed.)
    """
    pct_start = min(max(warmup_epochs / max(max_epochs, 1), 1e-3), 0.5)
    return torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=list(peak_lrs), total_steps=max(total_steps, 1),
                                               pct_start=pct_start, anneal_strategy="cos")


class SegmentationModule(SemanticMetricsMixin, pl.LightningModule):
    def __init__(self, cfg, **kwargs):
        """
        Unified segmentation module supporting multiple model architectures.
        
        Args:
            arch (str): Type of model, e.g., 'Unet', 'UnetPlusPlus', 'DeepLabV3Plus', etc.
            encoder_name (str): Name of the encoder, e.g., 'resnet34', 'efficientnet-b3'.
            in_channels (int): Number of input channels.
            out_classes (int): Number of output classes.
            mode (str): Loss and metric computation mode, 'binary' or 'multiclass'.
            **kwargs: Additional arguments for model configuration.
        """
        super().__init__()
        # Only what the model reads: the full config has label-mode paths that
        # need label.round, which the logger can't resolve outside mode=label.
        self.save_hyperparameters({
            "model": OmegaConf.to_container(cfg.model, resolve=True),
            "train": OmegaConf.to_container(cfg.train, resolve=True),
        })
        self.cfg = cfg
        self.arch_name=cfg.model.arch_name
        self.encoder_name=cfg.model.encoder_name
        self.encoder_weights=cfg.model.encoder_weights
        self.in_channels=cfg.model.in_channels
        self.out_classes=cfg.model.out_classes
        self.mode=cfg.model.mode
        self.ignore_index=cfg.model.ignore_index
        
        self.base_lr = cfg.train.lr.base_lr
        self.encoder_lr = self.base_lr * 0.1

        # Threshold for binary classification
        self.threshold = 0.5
        self.detail_cfg = detail_metrics_config(cfg)

        # Dynamically initialize the model
        # (Until 2026-12-09 no cfg.model option reached the constructor, so every model used SMP's defaults;
        # the configs' values then, e.g. decoder_segmentation_channels 256, equal those defaults.)
        # load_from_checkpoint passes the saved hyperparameters (model=..., train=...) back in as kwargs: they are
        # already in cfg, and must not reach the encoder (timm encoders reject unknown arguments; native ones ignored them)
        kwargs = {k: v for k, v in kwargs.items() if k not in ("model", "train")}
        self.model = build_smp_model(cfg.model, self.out_classes, **kwargs)

        # Configure loss function
        self.loss_strategy = cfg.train.loss.name
        self.loss_fn = self.configure_loss()

        # Metrics aggregation
        self.training_step_outputs = []
        self.validation_step_outputs = []
        self.test_step_outputs = []

    def configure_loss(self):
        """
        Configures the loss function based on the mode (binary or multiclass).
        """
        if self.mode == "binary":

            if self.loss_strategy == "DiceFocalLoss":
                return DiceFocalLoss(mode="binary", dice_weight=0.5, focal_weight=0.5)
            
            if self.loss_strategy == "DiceBCELoss":
                return DiceBCELoss()
            
            if self.loss_strategy == "DiceWithBoundaryLoss":
                return DiceWithBoundaryLoss(boundary_weight=0.2)
            
            if self.loss_strategy == "smpDiceLoss":
                return smp.losses.DiceLoss(smp.losses.BINARY_MODE, from_logits=True, ignore_index=self.ignore_index)

            if self.loss_strategy == "DiceSoftBCE":
                # Dice + BCE that both skip ignore_index pixels; train.loss.pos_weight up-weights class 1
                pos_weight = self.cfg.train.loss.get("pos_weight")
                dice = smp.losses.DiceLoss(smp.losses.BINARY_MODE, from_logits=True, ignore_index=self.ignore_index)
                bce = smp.losses.SoftBCEWithLogitsLoss(
                    ignore_index=-100 if self.ignore_index is None else self.ignore_index,
                    pos_weight=None if pos_weight is None else torch.tensor(float(pos_weight)))
                return lambda logits, targets: 0.5 * dice(logits, targets) + 0.5 * bce(logits, targets.float())
            
        elif self.mode == "multiclass":
            if self.loss_strategy in ("DiceCrossEntropy", "DiceFocal"):
                # Dice + cross-entropy, or Dice + softmax focal loss (DiceFocal; train.loss.gamma, default 2).
                # Optional train.loss.class_weights: one weight per class for the cross-entropy / focal term.
                dice = smp.losses.DiceLoss(smp.losses.MULTICLASS_MODE, from_logits=True, ignore_index=self.ignore_index)
                ignore = -100 if self.ignore_index is None else self.ignore_index   # cross_entropy needs an int
                w = self.cfg.train.loss.get("class_weights")
                w = None if w is None else torch.tensor(list(w), dtype=torch.float32)
                gamma = float(self.cfg.train.loss.get("gamma", 2.0))
                focal = self.loss_strategy == "DiceFocal"

                def second(logits, targets):
                    wt = None if w is None else w.to(logits.device)
                    if not focal:
                        return F.cross_entropy(logits, targets, weight=wt, ignore_index=ignore)
                    ce = F.cross_entropy(logits, targets, ignore_index=ignore, reduction="none")
                    pt = torch.exp(-ce)   # probability of the true class
                    fl = (1 - pt) ** gamma * ce
                    valid = targets != ignore
                    if wt is not None:
                        fl = fl * wt[targets.clamp(0, len(wt) - 1)]
                    return fl[valid].sum() / valid.sum().clamp(min=1)

                return lambda logits, targets: 0.5 * dice(logits, targets) + 0.5 * second(logits, targets)
            else:
                self.cfg.train.loss.name = "smpDiceLoss"
                return smp.losses.DiceLoss(smp.losses.MULTICLASS_MODE, from_logits=True, ignore_index=self.ignore_index)
            
        else:
            raise ValueError("Invalid mode. Choose 'binary' or 'multiclass'.")

    def configure_optimizers(self):
        
        head_lr = self.base_lr         # For segmentation head (often like decoder)
        # Safely check if model has a segmentation head
        if hasattr(self.model, 'segmentation_head'):
            segmentation_head_params = list(self.model.segmentation_head.parameters())
        else:
            segmentation_head_params = []

        optimizer = torch.optim.Adam([
            {"params": self.model.encoder.parameters(), "lr": self.encoder_lr}, # used to be 1e-3
            {"params": self.model.decoder.parameters(), "lr": self.base_lr}, # used to be 1e-3
            {"params": segmentation_head_params, "lr": head_lr},
        ])
        
        scheduler = make_lr_scheduler(
            optimizer,
            peak_lrs=[self.encoder_lr, self.base_lr, head_lr],
            total_steps=int(self.trainer.estimated_stepping_batches),  # optimizer steps for the whole fit
            max_epochs=self.trainer.max_epochs,
            warmup_epochs=self.cfg.train.lr.get("warmup_epochs", 1),
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1}}

    def forward(self, image):
        return self.model(image)

    def shared_step(self, batch, stage):
        images, masks, _ = batch
        masks = masks.long()
        
        if self.mode == "multiclass" and masks.ndim == 4 and masks.shape[1] == 1:
            masks = masks.squeeze(1)  # (B, H, W)
        
        # Forward pass
        logits = self.forward(images)
        # Compute the loss
        loss = self.loss_fn(logits, masks)

        if self.mode == "binary":
            prob_masks = torch.sigmoid(logits)
            pred_masks = (prob_masks > self.threshold).long()
        elif self.mode == "multiclass":
            prob_masks = torch.softmax(logits, dim=1)
            pred_masks = prob_masks.argmax(keepdim=True, dim=1)

        tp, fp, fn, tn = smp.metrics.get_stats(pred_masks, masks, mode=self.mode, num_classes=self.out_classes,
                                               ignore_index=self.ignore_index)
        result = {"loss": loss, "tp": tp, "fp": fp, "fn": fn, "tn": tn}
        if stage != "train":
            pred_2d = pred_masks.view(masks.shape[0], *masks.shape[-2:])
            gt_2d = masks.view(masks.shape[0], *masks.shape[-2:])
            if self.ignore_index is not None:  # ignored pixels count as neither foreground nor background
                keep = gt_2d != self.ignore_index
                pred_2d, gt_2d = pred_2d * keep, gt_2d * keep
            result["detail"] = detail_metrics(pred_2d, gt_2d, self.detail_cfg)
        return result

    @torch.no_grad()
    def predict_semantic(self, images: torch.Tensor) -> torch.Tensor:
        """(B, H, W) class indices for a (B, C, H, W) batch."""
        logits = self.forward(images)
        if self.mode == "binary":
            return (torch.sigmoid(logits[:, 0]) > self.threshold).long()
        return logits.argmax(dim=1)

    def training_step(self, batch, batch_idx):
        result = self.shared_step(batch, "train")
        self.log("train_loss", result["loss"], on_step=False, on_epoch=True, prog_bar=True)
        self.training_step_outputs.append(result)
        return result

    def validation_step(self, batch, batch_idx):
        result = self.shared_step(batch, "valid")
        self.log("valid_loss", result["loss"], on_step=False, on_epoch=True, prog_bar=True)
        self.validation_step_outputs.append(result)
        return result

    def test_step(self, batch, batch_idx):
        result = self.shared_step(batch, "test")
        self.test_step_outputs.append(result)
        return result
