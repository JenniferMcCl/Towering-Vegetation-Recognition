#--------------------------------------------------------------------------------------------------------------------------------
# Name:        io_utils
# Purpose:     I/O and utility helpers for raster and LAS processing.
#
# Author:      jennifer.mcclelland
#
# Created:     2025
# Copyright:   (c) jennifer.mcclelland 2025
#
#--------------------------------------------------------------------------------------------------------------------------------

from typing import Tuple, List, Optional
import os
import numpy as np
import rasterio
import matplotlib.pyplot as plt

# Internal import
from ld_modules.las_to_file_creator import LasToFileCreator

#TODO: Add class/namespace for better readability and adapt usage.

def find_matching_mask(rgb_path, mask_folder):
    """
    Given an RGB GeoTIFF path, find the mask file in mask_folder with the same ID.
    """
    rgb_base = os.path.splitext(os.path.basename(rgb_path))[0]  # e.g., "123_all_bands_r"
    rgb_id = rgb_base.replace("_all_bands_r", "")
    mask_filename = f"{rgb_id}_norm_mask.tif"
    mask_path = os.path.join(mask_folder, mask_filename)
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"No matching mask found for {rgb_path} at {mask_path}")
    return mask_path

def read_raster_bands(path: str) -> Tuple[np.ndarray, rasterio.Affine, object]:
    """
    Read all bands from a raster and return as numpy array shape (bands, H, W), transform, crs
    """
    with rasterio.open(path) as src:
        arr = src.read()
        transform = src.transform
        crs = src.crs
        descriptions = [src.tags(i + 1).get("description", f"band_{i+1}") for i in range(src.count)]
    return arr, transform, (crs, descriptions)

def save_raster_bands(path: str, arr: np.ndarray, transform: rasterio.Affine, crs, dtype=None, descriptions: Optional[List[str]] = None):
    """
    Save array (bands, H, W) to GeoTIFF. Overwrites existing.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    bands, h, w = arr.shape
    if dtype is None:
        dtype = arr.dtype
    with rasterio.open(
        path,
        'w',
        driver='GTiff',
        height=h,
        width=w,
        count=bands,
        dtype=dtype,
        transform=transform,
        crs=crs,
        nodata=-32768
    ) as dst:
        dst.write(arr)
        if descriptions:
            for i, desc in enumerate(descriptions, start=1):
                dst.update_tags(i, description=desc)

def safe_update_raster_bands(path: str, new_bands: np.ndarray, new_band_names: List[str], transform, crs, dtype=None, debug: bool = True, use_gpu_interp = True):
    """
    If raster exists, read it and append new bands that are missing (by name).
    If it doesn't exist, create new raster with new_bands.

    new_bands: (nb_new, H, W)
    new_band_names: list of names for new bands, length nb_new
    """
    if dtype is None:
        dtype = new_bands.dtype

    if os.path.exists(path):
        if debug: print(f"[io] Output raster exists: {path} — checking bands")
        with rasterio.open(path) as src:
            existing_data = src.read()
            existing_desc = [src.descriptions[i] or f"band_{i+1}" for i in range(src.count)]
            existing_crs = src.crs
            existing_transform = src.transform

        if debug: print(f"[io] Existing bands: {existing_desc}")

        # Determine missing bands
        missing_idx = [i for i, name in enumerate(new_band_names) if name not in existing_desc]

        if len(missing_idx) == 0:
            if debug: print("[io] No new bands to add.")
            return

        append_data = new_bands[missing_idx, :, :]
        combined = np.vstack([existing_data, append_data])
        combined_names = existing_desc + [new_band_names[i] for i in missing_idx]

        # Save to temporary and replace
        tmp_path = path + ".tmp.tif"
        save_raster_bands(tmp_path, combined, transform, crs if crs is not None else existing_crs, dtype=dtype, descriptions=combined_names)
        os.replace(tmp_path, path)
        if debug: print(f"[io] Appended {len(missing_idx)} band(s) and rewrote {path}")
    else:
        if debug: print(f"[io] Creating new raster {path} with {new_bands.shape[0]} bands")

        # Optionally: perform interpolation of NaNs inside closed regions (fill holes)
        if use_gpu_interp:
            if debug: print("[rgb] Applying PyTorch interpolation within closed valid areas")
            new_bands = fill_holes(new_bands)

        save_raster_bands(path, new_bands, transform, crs, dtype=dtype, descriptions=new_band_names)

def normalize_stack(stack: np.ndarray, nodata: float = -32768) -> np.ndarray:
    """
    Normalize each band in a stack to [0, 1], excluding a custom nodata value.
    stack: (bands, H, W)
    """
    norm_stack = np.empty_like(stack, dtype=np.float32)

    for i in range(stack.shape[0]):
        band = stack[i]
        mask = (band != nodata) & np.isfinite(band)
        valid = band[mask]

        if valid.size > 0:                     # if any valid values exist
            vmin, vmax = valid.min(), valid.max()
            if vmax > vmin:
                norm = np.full_like(band, nodata, dtype=np.float32)
                norm[mask] = (band[mask] - vmin) / (vmax - vmin)
                norm[mask] = np.clip(norm[mask], 0.0, 1.0)
                norm_stack[i] = norm
            else:
                norm_stack[i] = band.astype(np.float32)  # constant band
        else:
            norm_stack[i] = band.astype(np.float32)      # fully nodata band

    return norm_stack

def save_histograms(stack: np.ndarray, names: list, out_folder: str, tile_id):
    os.makedirs(out_folder, exist_ok=True)
    for i, name in enumerate(names):
        plt.figure(figsize=(4,3))
        plt.hist(stack[i].ravel(), bins=50, color='blue', alpha=0.7)
        plt.title(f'{name} histogram')
        plt.xlabel('Value')
        plt.ylabel('Count')
        plt.tight_layout()
        plot_path = os.path.join(out_folder, f"{tile_id}_{name}.png")
        plt.savefig(plot_path, dpi=150)
        plt.close()

def load_existing_stack(out_path: str):
    """
    Load raster stack and band names if the raster already exists.
    Returns: stack (bands,H,W), names (list of str)
    """
    with rasterio.open(out_path) as src:
        stack = src.read()  # shape: (bands, H, W)
        # Try to read band descriptions
        names = []
        for i in range(1, src.count + 1):
            desc = src.tags(i).get('description', f'band_{i}')
            names.append(desc)
    return stack.astype(np.float32), names

def fill_holes(stack):
    # For each band, apply interpolate only where band is NaN and inside closed region:
    for b in range(stack.shape[0]):
        band = stack[b]
        mask_valid = ~np.isnan(band)
        to_fill = (~mask_valid)
        if np.any(to_fill):
            filled = LasToFileCreator.interpolate_nans_ground_values(band)
            band[to_fill] = filled[to_fill]
            stack[b] = band
    return stack