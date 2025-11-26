#--------------------------------------------------------------------------------------------------------------------------------
# Name:        pc_metrics
# Purpose:     Compute per-pixel point-cloud metrics and provide a processing function that reads a LAZ/LAS
#              and writes/updates per-tile metric rasters.
#
# Author:      jennifer.mcclelland
#
# Created:     2025
# Copyright:   (c) jennifer.mcclelland 2025
#
#--------------------------------------------------------------------------------------------------------------------------------

# General imports
import os
import laspy
from typing import List, Tuple

# ML imports
import numpy as np
import pandas as pd
import scipy.ndimage as nd

# Internal imports
from dl_modules.io_utils import safe_update_raster_bands, normalize_stack, save_histograms
from ld_modules.las_to_file_creator import LasToFileCreator

CUSTOM_NODATA = -32768

# Set to add the classified layers to metrics
CLASSIFY = False

# Main function to compute the metrics for all tiles
def compute_pc_metrics(laz_path: str, out_folder: str, metrics: List[str] = None, downscale: bool = True, down_scale_factor: float = 0.5, debug: bool = True):
    """
    Read LAZ/LAS, compute pc metrics, and save/update output raster in out_folder.
    """
    las = laspy.read(laz_path)
    x, y, z = las.x, las.y, las.z

    if CLASSIFY:
        classification = las.classification
        classification = np.asarray(classification).astype(int)

    basename = os.path.splitext(os.path.basename(laz_path))[0]
    out_path = os.path.join(out_folder, basename + "_pc_metrics.tif")

    if os.path.exists(out_path):
        print(f"{out_path} already processed..")
        #return

    stack, names, transform = create_pc_stack(x, y, z, classification=classification, down_scale_factor=down_scale_factor, downscale=downscale, metrics=metrics)
    stack = normalize_stack(stack)

    # Save histogram plots
    hist_folder = os.path.join(out_folder, "histograms")
    save_histograms(stack, names, hist_folder, basename)

    if stack.shape[0] == 0:
        if debug: print("[pc] No metrics selected")
        return

    stack = np.where(stack == np.nan, CUSTOM_NODATA, stack)

    safe_update_raster_bands(out_path, stack, names, transform, crs="EPSG:25832", dtype=np.float32, debug=debug, use_gpu_interp=False)

    if debug: print(f"[pc] Saved PC metrics to {out_path}")

# Function to create the stack per tile.
def create_pc_stack(x: np.ndarray, y: np.ndarray, z: np.ndarray, classification: np.ndarray,
                    down_scale_factor: float = 0.2, downscale: bool = True,
                    metrics: List[str] = None) -> Tuple[np.ndarray, List[str], object]:
    """
    Compute point-cloud metrics aggregated per raster cell.
    Only vegetation points (classes 3, 4, 5) are used for metric computation.

    Returns:
        stack: (nbands, H, W)
        names: list of band names
        transform: raster transform for saving
        metrics: list of metric names to compute. Supported:
        ['count','mean','median','std','p25','p75','p95','max','density']

    """

    if metrics is None:
        metrics = ['count', 'mean', 'std', 'p25', 'p75', 'p95', 'max']

    if CLASSIFY:
        # --- Filter vegetation points before rasterization ---
        veg_classes = {3, 4, 5}
        veg_mask = np.isin(classification, list(veg_classes))
        x = x[veg_mask]
        y = y[veg_mask]
        z = z[veg_mask]
        classification = classification[veg_mask]

    # --- Raster geometry ---
    width, height, col, row, x_s, y_s, transform = LasToFileCreator.get_raster_and_shifted(
        x, y, down_scale_factor, downscale
    )

    if CLASSIFY:
        # --- Create class map for later reference. Not used since pc metrics are not interpolated. ---
        class_array = np.full((height, width), np.nan, dtype=np.float32)
        class_array[row, col] = classification
        valid_mask = np.isin(class_array, list(veg_classes))

    # --- DataFrame + aggregation ---
    df = pd.DataFrame({'row': row, 'col': col, 'z': np.asarray(z).astype(float)})
    grouped = df.groupby(['row', 'col'])['z']
    agg = grouped.agg(['count', 'mean', 'std', 'max'])

    # --- Percentiles ---
    p25 = grouped.quantile(0.25).rename('p25')
    p50 = grouped.quantile(0.50).rename('p50')
    p75 = grouped.quantile(0.75).rename('p75')
    p95 = grouped.quantile(0.95).rename('p95')

    # --- Initialize maps ---
    count_map = np.zeros((height, width), dtype=np.float32)
    mean_map = np.full((height, width), np.nan, dtype=np.float32)
    std_map = np.full((height, width), np.nan, dtype=np.float32)
    max_map = np.full((height, width), np.nan, dtype=np.float32)
    p25_map = np.full((height, width), np.nan, dtype=np.float32)
    p50_map = np.full((height, width), np.nan, dtype=np.float32)
    p75_map = np.full((height, width), np.nan, dtype=np.float32)
    p95_map = np.full((height, width), np.nan, dtype=np.float32)

    # --- Assign aggregated stats ---
    if not agg.empty:
        rows, cols = zip(*agg.index)
        rows, cols = np.array(rows), np.array(cols)
        count_map[rows, cols] = agg['count'].values
        mean_map[rows, cols] = agg['mean'].values
        std_map[rows, cols] = np.nan_to_num(agg['std'].values, nan=0.0)
        max_map[rows, cols] = agg['max'].values

    # --- Percentile assignment ---
    for series, target_map in [
        (p25, p25_map),
        (p50, p50_map),
        (p75, p75_map),
        (p95, p95_map),
    ]:
        if not series.empty:
            rows, cols = zip(*series.index)
            rows, cols = np.array(rows), np.array(cols)
            target_map[rows, cols] = series.values

    # --- Smoothed count and density ---
    count_map = nd.uniform_filter(count_map, size=3, mode='constant', cval=0) * 9
    density_map = count_map / 0.36  # points per 0.2m pixel²

    # --- Assemble outputs ---
    maps = {
        'count': count_map,
        'mean': mean_map,
        'std': std_map,
        'max': max_map,
        'p25': p25_map,
        'p50': p50_map,
        'p75': p75_map,
        'p95': p95_map,
        'density': density_map
    }

    # --- Optional derived metrics ---
    if 'height_cv' in metrics:
        maps['height_cv'] = _compute_height_cv(mean_map, std_map)

    stack_list, name_list = [], []
    for m in metrics:
        if m in maps:
            stack_list.append(maps[m][np.newaxis, ...].astype(np.float32))
            name_list.append(m)

    if len(stack_list) == 0:
        return np.zeros((0, height, width), dtype=np.float32), [], transform

    stack = np.vstack(stack_list)

    return stack, name_list, transform

# Helper method
def _compute_height_cv(mean_map, std_map):
    """Return height coefficient of variation = std / mean (nan-safe)."""

    cv = np.zeros_like(mean_map, dtype=np.float32)
    mask = mean_map != 0
    cv[mask] = std_map[mask] / mean_map[mask]
    return cv

