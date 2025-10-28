"""
pc_metrics.py
Compute per-pixel point-cloud metrics and provide a processing function that reads a LAZ/LAS
and writes/updates per-tile metric rasters.
"""

import numpy as np
import pandas as pd
import laspy
from typing import List, Tuple
from dl_modules.io_utils import safe_update_raster_bands, normalize_stack, save_histograms, fill_holes
import os

from ld_modules.las_to_file_creator import LasToFileCreator

def _compute_height_cv(mean_map, std_map):
    """Return height coefficient of variation = std / mean (nan-safe)."""
    cv = np.zeros_like(mean_map, dtype=np.float32)
    mask = mean_map != 0
    cv[mask] = std_map[mask] / mean_map[mask]
    return cv

def compute_pc_metrics(x: np.ndarray, y: np.ndarray, z: np.ndarray, down_scale_factor: float = 0.2, downscale: bool = True,
                       metrics: List[str] = None, debug: bool = True, options= None) -> Tuple[np.ndarray, List[str], object]:
    """
    Compute point-cloud metrics aggregated per raster cell.

    Returns:
        stack: (nbands, H, W)
        names: list of band names
        transform: raster transform for saving
    metrics: list of metric names to compute. Supported:
        ['count','mean','median','std','p25','p75','p95','max','density']
    """
    if metrics is None:
        metrics = ['count','mean','std','p25','p75','p95','max']

    width, height, col, row, x_s, y_s, transform = LasToFileCreator.get_raster_and_shifted(x, y, down_scale_factor, downscale)

    df = pd.DataFrame({'row': row, 'col': col, 'z': np.asarray(z).astype(float)})
    # group by row,col
    grouped = df.groupby(['row','col'])['z']
    agg = grouped.agg(['count','mean','std','max'])
    # percentiles
    p25 = grouped.quantile(0.25).rename('p25')
    p50 = grouped.quantile(0.50).rename('p50')
    p75 = grouped.quantile(0.75).rename('p75')
    p95 = grouped.quantile(0.95).rename('p95')

    # prepare maps
    count_map = np.zeros((height, width), dtype=np.float32)
    mean_map = np.full((height, width), np.nan, dtype=np.float32)
    std_map = np.full((height, width), np.nan, dtype=np.float32)
    max_map = np.full((height, width), np.nan, dtype=np.float32)
    p25_map = np.full((height, width), np.nan, dtype=np.float32)
    p50_map = np.full((height, width), np.nan, dtype=np.float32)
    p75_map = np.full((height, width), np.nan, dtype=np.float32)
    p95_map = np.full((height, width), np.nan, dtype=np.float32)


    for (r,c), group in agg.iterrows():
        if 0 <= r < height and 0 <= c < width:
            count_map[r,c] = group['count']
            mean_map[r,c] = group['mean']
            std_map[r,c] = 0.0 if np.isnan(group['std']) else group['std']
            max_map[r,c] = group['max']

    for (r,c), val in p25.items():
        if 0 <= r < height and 0 <= c < width:
            p25_map[r,c] = val
    for (r,c), val in p50.items():
        if 0 <= r < height and 0 <= c < width:
            p50_map[r,c] = val
    for (r,c), val in p75.items():
        if 0 <= r < height and 0 <= c < width:
            p75_map[r,c] = val
    for (r,c), val in p95.items():
        if 0 <= r < height and 0 <= c < width:
            p95_map[r,c] = val

    density_map = count_map  # counts per pixel, caller can normalize by area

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

    if 'height_cv' in metrics:
        maps['height_cv'] = _compute_height_cv(mean_map, std_map)

    stack_list = []
    name_list = []
    for m in metrics:
        if m in maps:
            stack_list.append(maps[m][np.newaxis,...].astype(np.float32))
            name_list.append(m)

    if len(stack_list) == 0:
        return np.zeros((0, height, width), dtype=np.float32), [], transform

    stack = np.vstack(stack_list)
    stack = normalize_stack(stack)

    return stack, name_list, transform

def process_point_cloud(laz_path: str, out_folder: str, metrics: List[str] = None, downscale: bool = True, down_scale_factor: float = 0.5, debug: bool = True):
    """
    Read LAZ/LAS, compute pc metrics, and save/update output raster in out_folder.
    """
    las = laspy.read(laz_path)
    x, y, z = las.x, las.y, las.z
    basename = os.path.splitext(os.path.basename(laz_path))[0]
    out_path = os.path.join(out_folder, basename + "_pc_metrics.tif")

    if os.path.exists(out_path):
        print(f"{out_path} already processed..")
        #return

    stack, names, transform = compute_pc_metrics(x, y, z, down_scale_factor=down_scale_factor, downscale=downscale, metrics=metrics, debug=debug)

    stack = normalize_stack(stack)

    # Save histogram plots
    hist_folder = os.path.join(out_folder, "histograms")
    save_histograms(stack, names, hist_folder, basename)

    if stack.shape[0] == 0:
        if debug: print("[pc] No metrics selected")
        return

    safe_update_raster_bands(out_path, stack, names, transform, crs="EPSG:25832", dtype=np.float32, debug=debug)

    if debug: print(f"[pc] Saved PC metrics to {out_path}")
