# Multimodal Vegetation Segmentation Pipeline

This project implements a deep-learning segmentation pipeline using fused RGB metrics, 
LiDAR point-cloud metrics (including height variability), 
and vector-derived metrics to classify vegetation into 6 predefined vegetation classes. 
It is designed for processing remote-sensing data with the aim of training a U-Net segmentation model 
on multi-band raster inputs. The input data is expected to be normalized and have a resolution of 20 cm²
resulting in 5000 x 5000 pixel. The no data values must be set to -32768.

## Folder Structure and Input Data

You will supply four folders:

- RGB_FOLDER: Contains per-tile GeoTIFFs of RGB-derived metrics.
- PC_FOLDER: Contains per-tile GeoTIFFs of point-cloud (LiDAR) derived metrics.
- VECTOR_FOLDER: Contains per-tile GeoTIFFs of vector-derived metrics.
- LABEL_FOLDER: Contains per-tile ground-truth label rasters with integer class labels 0..6; values outside 0..6 will be mapped to class 7 (Others).

Tiles are matched by tile_id in the filename.

## What the Script Does

1. Matches inputs across folders by tile_id.
2. Creates Dataset and DataLoader with augmentations.
3. Builds a U-Net model for semantic segmentation on fused multimodal data.
4. Creates patches of a given size and overlap percentage and saves.
5. Checks for balance between classes. Randomly duplicates, mirrors and rotates to balance classes via a given balance foctor.
6. Optionally splits into train and validation sets by tile to avoid spatial leakage (80:20 as standard).
7. Evaluates with per-class IoU and F1 scores, saving the best model.
8. Option to reload training and continue with further epochs.
9. Option to select and train pre-weighted ResNet model. 

## Fusion Strategy

Early fusion: all metric bands are stacked and passed to the U-Net as a single tensor.

## Hyperparameters and Rationale

- Base filters = 32
- Learning rate = 1e-4
- Weight decay = 1e-5
- Adam optimizer
- Epochs = 60
- Batch size = 4
- Tile-based train and validation split optional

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
