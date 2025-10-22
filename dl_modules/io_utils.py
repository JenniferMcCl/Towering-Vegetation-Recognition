"""
io_utils.py
I/O and utility helpers for raster and LAS processing.

Provides:
- get_raster_and_shifted
- read_raster_bands, save_raster_bands
- safe_update_raster_bands
- las_to_class_mask_geotiff (writes mask and returns array)
- ensure_mask_folder_for_laz
"""

from typing import Tuple, List, Optional
import os
import numpy as np
import rasterio
from rasterio.transform import from_origin
import laspy
import pandas as pd


def get_raster_and_shifted(x: np.ndarray, y: np.ndarray, down_scale_factor: float = 0.2, downscale: bool = True
                          ) -> Tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, rasterio.Affine]:
    """
    Create pixel indices for given coordinates using the same logic as in your original helper.

    Returns:
        width, height, col, row, x_shifted, y_shifted, transform
    """
    x = np.asarray(x)
    y = np.asarray(y)
    x_shifted = x - x.min()
    y_shifted = y - y.min()
    pixel_size = 1.0 * down_scale_factor if downscale else 1.0

    width = int(np.ceil(x_shifted.max() / pixel_size))
    height = int(np.ceil(y_shifted.max() / pixel_size))

    print(f"[io] Output image: {width} x {height} pixels (pixel size: {pixel_size} m)")

    # Convert coordinates to pixel indices
    col = np.floor(x_shifted / pixel_size).astype(int)
    row = height - np.floor(y_shifted / pixel_size).astype(int) - 1

    # Clip to valid range
    col = np.clip(col, 0, width - 1)
    row = np.clip(row, 0, height - 1)

    # Create raster transform (top-left origin)
    transform = from_origin(x.min(), y.max(), pixel_size, pixel_size)

    return width, height, col, row, x_shifted, y_shifted, transform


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

def read_raster_bands_2(geotiff_path: str):
    """
    Reads a GeoTIFF file and returns its bands as a numpy array, transformation matrix, and metadata.
    """
    with rasterio.open(geotiff_path) as src:
        arr = src.read()
        transform = src.transform
        metadata = (src.crs, src.descriptions)
    return arr, transform, metadata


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
        crs=crs
    ) as dst:
        dst.write(arr)
        if descriptions:
            for i, desc in enumerate(descriptions, start=1):
                dst.update_tags(i, description=desc)


def safe_update_raster_bands(path: str, new_bands: np.ndarray, new_band_names: List[str], transform, crs, dtype=None, debug: bool = True):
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
            existing_desc = [src.tags(i + 1).get("description", f"band_{i+1}") for i in range(src.count)]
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
        save_raster_bands(path, new_bands, transform, crs, dtype=dtype, descriptions=new_band_names)


def ensure_mask_folder_for_laz(laz_path: str) -> str:
    """
    Create a 'mask' folder next to the folder containing the LAZ file.
    e.g., /data/tiles/tile123.laz -> create /data/mask and return /data/mask/tile123_mask.tif
    """
    laz_dir, laz_name = os.path.split(laz_path)
    parent = os.path.dirname(laz_dir)
    mask_dir = os.path.join(parent, "mask")
    os.makedirs(mask_dir, exist_ok=True)
    mask_name = os.path.splitext(laz_name)[0] + "_mask.tif"
    return os.path.join(mask_dir, mask_name)


def las_to_class_mask_geotiff(las_path: str,
                              output_tiff_path: str,
                              downscale: bool = True,
                              down_scale_factor: float = 1.0,
                              classes: list = None,
                              fill_holes: bool = True,
                              hole_size: int = 3,
                              debug: bool = True) -> np.ndarray:
    """
    Create and save a uint8 0/1 mask for given classes.
    Returns mask array (H, W).
    """
    if classes is None or len(classes) == 0:
        raise ValueError("Must provide at least one class in 'classes'")

    las = laspy.read(las_path)
    x, y = las.x, las.y
    las_classes = np.asarray(las.classification, dtype=np.int32)

    width, height, col, row, x_s, y_s, transform = get_raster_and_shifted(x, y, down_scale_factor, downscale)

    if debug:
        print(f"[mask] Raster size: {width}x{height}, transform: {transform}")

    mask_array = np.zeros((height, width), dtype=np.uint8)

    point_mask = np.isin(las_classes, classes)
    if np.any(point_mask):
        # set occupied pixels to 1
        mask_array[row[point_mask], col[point_mask]] = 1
        if debug: print(f"[mask] Marked {np.sum(point_mask)} points -> unique pixels {np.count_nonzero(mask_array)}")
    else:
        if debug: print("[mask] No points matched classes -> all zeros")

    if fill_holes:
        from scipy.ndimage import binary_closing
        struct = np.ones((hole_size, hole_size), dtype=bool)
        mask_array = binary_closing(mask_array.astype(bool), structure=struct).astype(np.uint8)
        if debug: print("[mask] Applied binary_closing fill_holes")

    # Save the mask
    os.makedirs(os.path.dirname(output_tiff_path), exist_ok=True)
    with rasterio.open(
        output_tiff_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype=rasterio.uint8,
        transform=transform,
        crs="EPSG:25832"
    ) as dst:
        dst.write(mask_array, 1)
        dst.update_tags(1, description=f"Class presence mask (classes={sorted(set(map(int, classes)))})")

    if debug:
        unique, counts = np.unique(mask_array, return_counts=True)
        print(f"[mask] Written {output_tiff_path}. Values: {dict(zip(unique.tolist(), counts.tolist()))}")

    return mask_array
