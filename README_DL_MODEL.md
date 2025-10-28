# Multimodal Vegetation Segmentation Pipeline

This project implements a deep-learning segmentation pipeline using fused RGB metrics, LiDAR point-cloud metrics (including height variability), and vector-derived metrics to classify vegetation into 7 predefined classes plus Others (class 7). It is designed for processing remote-sensing data with the aim of training a U-Net segmentation model on multi-band raster inputs.

## Folder Structure and Input Data

You will supply four folders:

- RGB_FOLDER: Contains per-tile GeoTIFFs of RGB-derived metrics.
- PC_FOLDER: Contains per-tile GeoTIFFs of point-cloud (LiDAR) derived metrics.
- VECTOR_FOLDER: Contains per-tile GeoTIFFs of vector-derived metrics.
- LABEL_FOLDER: Contains per-tile ground-truth label rasters with integer class labels 0..6; values outside 0..6 will be mapped to class 7 (Others).

Tiles are matched by tile_id in the filename.

## What the Script Does

1. Matches inputs across folders by tile_id.
2. Creates Dataset and DataLoader with normalization and augmentations.
3. Builds a U-Net model for semantic segmentation on fused multimodal data.
4. Splits into train and validation sets by tile to avoid spatial leakage.
5. Evaluates with per-class IoU and F1 scores, saving the best model.

## Fusion Strategy

Early fusion: all metric bands are stacked and passed to the U-Net as a single tensor.

## Hyperparameters and Rationale

- Base filters = 32
- Learning rate = 1e-3
- Weight decay = 1e-5
- Adam optimizer
- Epochs = 60
- Batch size = 4
- Per-band normalization
- Tile-based train and validation split

These values are chosen based on findings from recent literature on remote sensing segmentation with LiDAR and RGB fusion.

## Height Coefficient of Variation

The height coefficient of variation (std_height / mean_height) is included as an additional LiDAR band to capture canopy structural variability.

## Selected References

1. https://www.mdpi.com/2072-4292/16/15/2729
2. https://arxiv.org/abs/2108.07661
3. https://openaccess.thecvf.com/content/ICCV2023/papers/Liu_UniSeg_A_Unified_Multi-Modal_LiDAR_Segmentation_Network_and_the_OpenPCSeg_ICCV_2023_paper.pdf
4. https://www.mdpi.com/2072-4292/13/3/442
5. https://besjournals.onlinelibrary.wiley.com/doi/10.1111/1365-2656.13945

## How to Run

Set the four folder paths at the top of train_fusion_unet.py, then run:

    python train_fusion_unet.py

The output includes the best model checkpoint and logs.

## Future Improvements

- Patch extraction for high-resolution tiling
- Pretrained encoder backbones
- Class weighting or focal loss
- Late fusion architectures
- CRS alignment verification