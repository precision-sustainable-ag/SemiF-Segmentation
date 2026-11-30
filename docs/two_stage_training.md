# Two-stage soybean and weed training

This workflow uses two Segmentation Models PyTorch (SMP) models:

1. The existing `plant_segmentor.pth` predicts vegetation versus soil. Its weights are frozen.
2. A new model learns soybean versus weed from RGB images. Soil pixels are ignored in its training loss.

For a final prediction, the code combines the vegetation probability with the new model's soybean and weed probabilities. Stage 1 is **not retrained** by this workflow. The training code is in [src/two_stage.py](../src/two_stage.py); [main.py](../main.py) selects it through `mode: train_two_stage`.

## Data and settings

The dataset directory set by `SOYBEAN_DATASET_DIR` must contain `COMPLETE`, `train.csv`, `val.csv`, `test.csv`, and the images and masks listed in those CSVs. Mask values are `0` soil, `1` soybean, and `2` weed. The code uses these splits as supplied; do not run the older split script on this dataset.

Edit [conf/soybean_two_stage.yaml](../conf/soybean_two_stage.yaml) to change:

| Setting | Use |
| --- | --- |
| `dataset.root` | Dataset directory containing the split CSVs. |
| `stage1.checkpoint` | Existing vegetation model file. |
| `stage1.architecture`, `stage1.encoder` | Must match that checkpoint; currently U-Net and `mit_b4`. |
| `stage2.*` | New soybean/weed model and inference tile settings. |
| `train.*` | GPU, epochs, batch size, patch sampling, and validation frequency. |
| `mlflow.*` | Tracking database, artifacts, checkpoints, and run name. |

You can also override any setting on the command line. `stage1.threshold` controls the reported vegetation-recall check; it does **not** change the final three-class prediction.

## Create the environment

Set these paths for your machine. Replace each `/path/to/...` value with an absolute path:

```bash
export REPO_DIR="/path/to/SemiF-Segmentation"
export VENV_DIR="/path/to/scratch/semif-seg-venv"
export SOYBEAN_DATASET_DIR="/path/to/soybean_v1"
export PLANT_SEGMENTOR_CHECKPOINT="/path/to/plant_segmentor.pth"
export SOYBEAN_OUTPUT_DIR="/path/to/training-output"
```

The last three variables fill the path placeholders in [conf/soybean_two_stage.yaml](../conf/soybean_two_stage.yaml). Set them in each new shell session before training. `SOYBEAN_OUTPUT_DIR` must be an absolute path; the code creates its output directories.

On a machine with a driver that supports CUDA 12.4, create the environment once:

```bash
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r "$REPO_DIR/requirements.txt"
```

For later sessions, run the export block again, then `source "$VENV_DIR/bin/activate"`.

## Full training

From the repository directory, run with the full train, validation, and test splits:

```bash
cd "$REPO_DIR"
python main.py --config-name soybean_two_stage
```

The default is 30 epochs. Validation runs every five epochs and selects the best checkpoint by the mean soybean and weed IoU of the **combined** output. Test evaluation runs once after checkpoint selection. Increase or reduce batch size if GPU memory requires it, for example `train.batch_size=4`.

## Find the results

The command prints the MLflow run IDs and checkpoint path. With the path variables above:

- Best stage-two weights: `$SOYBEAN_OUTPUT_DIR/models/two_stage/<run-id>/best_stage2.pth`
- MLflow database: `$SOYBEAN_OUTPUT_DIR/mlflow/tracking.db`
- MLflow artifacts: `$SOYBEAN_OUTPUT_DIR/mlflow/artifacts/`

MLflow records the resolved config, data and checkpoint hashes, training loss, validation metrics, confusion matrices, and a copy of the best checkpoint. The test evaluation is recorded as a linked MLflow run. Deployment needs **both** the original stage-one checkpoint and the new stage-two checkpoint.
