"""
rgb_metrics.py
Compute RGB-based texture/edge/orientation metrics and provide a processing function
that reads an input raster, computes selected bands, optionally fills NaNs inside
valid regions using PyTorch interpolation constrained by morphological closing,
and saves/updates the output raster.
"""

import numpy as np
from skimage import filters, measure
from scipy.ndimage import generic_filter
from typing import Dict, List, Tuple
from dl_modules.io_utils import read_raster_bands, safe_update_raster_bands
from dl_modules.utils import interpolate_nans_ground_values
from scipy.ndimage import binary_closing
import rasterio
import os

def _to_gray(rgb: np.ndarray) -> np.ndarray:
    if rgb.shape[0] < 3:
        arr = rgb[0].astype(np.float32)
        return (arr - arr.min()) / (arr.max() - arr.min() + 1e-9)
    r = rgb[0].astype(np.float32)
    g = rgb[1].astype(np.float32)
    b = rgb[2].astype(np.float32)
    gray = 0.2989 * r + 0.5870 * g + 0.1140 * b
    gray = (gray - gray.min()) / (gray.max() - gray.min() + 1e-9)
    return gray

def compute_sobel_magnitude(rgb: np.ndarray) -> np.ndarray:
    gray = _to_gray(rgb)
    gx = filters.sobel_h(gray)
    gy = filters.sobel_v(gray)
    mag = np.hypot(gx, gy)
    return mag.astype(np.float32)

def compute_sobel_direction(rgb: np.ndarray) -> np.ndarray:
    gray = _to_gray(rgb)
    gx = filters.sobel_h(gray)
    gy = filters.sobel_v(gray)
    angle = np.arctan2(gy, gx)
    return angle.astype(np.float32)

def compute_local_std(band: np.ndarray, window_size: int = 5) -> np.ndarray:
    def _std(values):
        return np.std(values)
    footprint = np.ones((window_size, window_size))
    out = generic_filter(band.astype(np.float32), _std, footprint=footprint, mode='mirror')
    return out.astype(np.float32)

def compute_cc_size_roundness(gray: np.ndarray, threshold: float = 0.2, min_size: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    binary = gray > threshold
    labeled = measure.label(binary, connectivity=2)
    props = measure.regionprops(labeled)
    H, W = gray.shape
    size_map = np.zeros((H, W), dtype=np.float32)
    round_map = np.zeros((H, W), dtype=np.float32)
    for p in props:
        if p.area < min_size:
            continue
        coords = p.coords
        size_map[coords[:,0], coords[:,1]] = p.area
        perim = p.perimeter if p.perimeter > 0 else 1.0
        round_map[coords[:,0], coords[:,1]] = 4.0 * np.pi * p.area / (perim * perim + 1e-9)
    return size_map, round_map

def create_metric_stack(rgb_arr: np.ndarray, index_bands: Dict[str, np.ndarray], options: Dict) -> Tuple[np.ndarray, List[str]]:
    bands = []
    names = []
    H, W = rgb_arr.shape[1], rgb_arr.shape[2]

    if options.get('sobel', True):
        print("[rgb] Computing Sobel magnitude")
        bands.append(compute_sobel_magnitude(rgb_arr)[np.newaxis,...]); names.append('sobel_mag')
    if options.get('sobel_dir', False):
        print("[rgb] Computing Sobel direction")
        bands.append(compute_sobel_direction(rgb_arr)[np.newaxis,...]); names.append('sobel_dir')
    if options.get('local_std', True):
        w = options.get('local_std_window', 5)
        print(f"[rgb] Computing local std window={w}")
        bands.append(compute_local_std(_to_gray(rgb_arr), window_size=w)[np.newaxis,...]); names.append(f'local_std_{w}')
    if options.get('cc_shape', False):
        thr = options.get('cc_threshold', 0.2)
        ms, mr = compute_cc_size_roundness(_to_gray(rgb_arr), threshold=thr, min_size=options.get('cc_min_size',5))
        bands.append(ms[np.newaxis,...]); names.append('cc_size')
        bands.append(mr[np.newaxis,...]); names.append('cc_roundness')
    # index bands
    if index_bands:
        for key, arr in index_bands.items():
            bands.append(arr[np.newaxis,...]); names.append(key)
    if len(bands) == 0:
        return np.zeros((0,H,W), dtype=np.float32), []
    stack = np.vstack(bands)
    return stack.astype(np.float32), names

def process_rgb_raster(geotiff_path: str, out_folder: str, options: Dict, use_gpu_interpolation: bool = False, debug: bool = True):
    """
    Read raster, compute selected RGB metrics, optionally apply PyTorch interpolation
    constrained to morphological-close of valid pixels, and save bands (append if exists).
    """
    arr, transform, ob = read_raster_bands(geotiff_path)
    crs_obj, descs = ob  # read_raster_bands returns (crs, descriptions)
    # arr: (bands, H, W)
    if arr.shape[0] >= 3:
        rgb = arr[:3].astype(np.float32)
    else:
        rgb = np.tile(arr[0:1].astype(np.float32), (3,1,1))

    index_bands = {}
    if arr.shape[0] > 3:
        for i in range(3, arr.shape[0]):
            index_bands[f'index_{i-2}'] = arr[i].astype(np.float32)

    stack, names = create_metric_stack(rgb, index_bands, options)
    if stack.shape[0] == 0:
        if debug: print(f"[rgb] No metrics requested for {geotiff_path}")
        return

    # Optionally: perform interpolation of NaNs inside closed regions (fill holes)
    if use_gpu_interpolation:
        if debug: print("[rgb] Applying PyTorch interpolation within closed valid areas")
        # create validity mask from any non-NaN band (here use brightness)
        gray = _to_gray(rgb)
        valid = ~np.isnan(gray)
        # morphological closing to define regions to fill
        struct = np.ones((3,3), dtype=bool)
        closed = binary_closing(valid, structure=struct)
        # For each band, apply interpolate only where band is NaN and inside closed region:
        for b in range(stack.shape[0]):
            band = stack[b]
            mask_valid = ~np.isnan(band)
            to_fill = (~mask_valid) & closed
            if np.any(to_fill):
                filled = interpolate_nans_ground_values(band)
                band[to_fill] = filled[to_fill]
                stack[b] = band

    # Save stack to out_folder
    basename = os.path.splitext(os.path.basename(geotiff_path))[0]
    out_path = os.path.join(out_folder, basename + "_rgb_metrics.tif")
    safe_update_raster_bands(out_path, stack, names, transform, crs_obj, dtype=np.float32, debug=debug)
    if debug: print(f"[rgb] Saved metrics to {out_path}")
