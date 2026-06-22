# Cattle Attributes: Gender Classification and Weight Estimation

This project organizes experiments for estimating cattle attributes from RGB images. The cleaned notebook is preserved under `notebooks/`, and the main workflow has been split into reusable scripts under `src/`.

The notebook was originally built on the BMGF livestock weight computer vision dataset. Dataset images, generated depth maps, TensorFlow cache files, and trained model weights are intentionally not committed.

## Results Captured From The Notebook

| Task | Model | Metric |
| --- | --- | --- |
| Gender classification | EfficientNetB4 | Accuracy 0.92, male recall 0.84 |
| Gender classification | EfficientNetB4 + ConvNeXtTiny hybrid | Accuracy 0.92, male recall 0.85 |
| Weight regression | RGB + generated depth dual-stream model | MAE 23.97 kg, R2 0.4432 |
| Weight regression | Log-space gated RGB + depth model | MAE 26.49 kg, R2 0.3673 |

The strongest recorded weight model is the simple RGB + depth dual-stream model.

## Project Structure

```text
Cattle_Attributes/
├── README.md
├── notebooks/
│   └── cattle-weight-detection-compartmentalized.ipynb
├── src/
│   ├── data_preparation.py
│   ├── generate_depth_maps.py
│   ├── train_gender_model.py
│   └── train_weight_model_rgb_depth.py
├── results/
│   ├── gender_confusion_matrix.png
│   ├── weight_prediction_scatter.png
│   └── error_analysis.png
├── requirements.txt
├── .gitignore
└── LICENSE
```

## Setup

Create an environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For Kaggle notebooks, most core dependencies are already available. Depth generation additionally needs PyTorch and the Depth Anything V2 code/weights.

## Data Preparation

Prepare the metadata CSV from the dataset root. The dataset root should be the directory that contains the `Pixel` tree used by the original notebook.

```bash
python src/data_preparation.py \
  --dataset-dir "/path/to/Pixel" \
  --output data/metadata_side.csv \
  --side-only
```

The output CSV contains:

```text
image_path,mask_path,weight,view,gender
```

## Depth Map Generation

Generate depth maps and attach the resulting `.npy` paths to the metadata file:

```bash
python src/generate_depth_maps.py \
  --metadata data/metadata_side.csv \
  --output-metadata data/metadata_side_with_depth.csv \
  --output-dir data/depth_maps_npy \
  --repo-dir Depth-Anything-V2 \
  --checkpoint checkpoints/depth_anything_v2_vits.pth \
  --setup
```

Use `--setup` when the Depth Anything V2 repo and checkpoint are not already present.

## Training

Train the gender classifier:

```bash
python src/train_gender_model.py \
  --metadata data/metadata_side.csv \
  --model-type hybrid \
  --model-output models/best_hybrid_gender.keras \
  --results-dir results
```

Train the best recorded weight model, the RGB + depth dual-stream model:

```bash
python src/train_weight_model_rgb_depth.py \
  --metadata data/metadata_side_with_depth.csv \
  --model-output models/best_weight_rgb_depth.keras \
  --results-dir results
```

## Notebook

The compartmentalized notebook is available at:

```text
notebooks/cattle-weight-detection-compartmentalized.ipynb
```

It preserves the original experiments and outputs while grouping the workflow into logical sections:

1. Dataset construction and checks
2. Side-view filtering and EDA
3. Depth map generation
4. Gender classification
5. RGB-only weight regression
6. RGB + depth weight regression
7. Error analysis

## Notes

- Do not commit the dataset, generated depth maps, TensorFlow cache folders, or trained model weights.
- The scripts default to side-view cattle images because the strongest notebook experiments were trained on side views.
- Running multiple notebook modeling sections in one session can overwrite shared variables such as `model`, `train_ds`, `val_ds`, and `test_ds`.
