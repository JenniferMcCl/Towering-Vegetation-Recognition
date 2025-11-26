#--------------------------------------------------------------------------------------------------------------------------------
# Name:        rgb_metrics
# Purpose:     Compute RGB-based texture/edge/orientation metrics and provide a processing function that reads an input raster, computes selected bands,
#              optionally fills NaNs inside valid regions using PyTorch interpolation constrained by morphological closing, and saves/updates the output raster.
#
# Author:      jennifer.mcclelland
#
# Created:     2025
# Copyright:   (c) jennifer.mcclelland 2025
#
#--------------------------------------------------------------------------------------------------------------------------------


# General imports
import os
import rasterio
from typing import Dict, List, Tuple

# ML imports
import numpy as np
from rasterio.transform import Affine
from skimage import filters, measure
from skimage.feature import structure_tensor
from scipy.ndimage import generic_filter
from scipy.ndimage import binary_erosion

# Threading
from concurrent.futures import ThreadPoolExecutor, as_completed

# Internal imports
from ld_modules.las_to_file_creator import LasToFileCreator
from dl_modules.io_utils import (read_raster_bands, safe_update_raster_bands,
                                 normalize_stack, save_histograms, load_existing_stack,
                                 find_matching_mask, fill_holes)

NODATA_VALUE = -32768
CLASSIFY = False

# Main method to create RGB based metrics for all tiles.
def compute_rgb_raster_metrics(geotiff_path: str, out_folder: str, mask_folder: str, options: dict, use_gpu_interpolation=True, debug=True):
    # Load RGB
    arr, transform, ob = read_raster_bands(geotiff_path)
    crs_obj, descs = ob

    # remove top row (row 0) and rightmost column (last column)
    if arr.size > 250000000:
        arr = arr[:, 1:, :-1]
        pixel_size_y = transform.e  # should be negative
        transform = Affine(
            transform.a, transform.b, transform.c,
            transform.d, transform.e, transform.f - pixel_size_y
        )
        print(f"[RGB] Size adapted to {arr.size} pixels.")

    if arr.shape[0] >= 3:
        rgb = arr[:3].astype(np.float32)
    else:
        rgb = np.tile(arr[0:1].astype(np.float32), (3,1,1))

    # Save grayscale
    basename = os.path.splitext(os.path.basename(geotiff_path))[0]
    gray_filename = basename + "_gray.tif"
    gray_path = os.path.join(out_folder, "gray", gray_filename)
    os.makedirs(os.path.dirname(gray_path), exist_ok=True)
    gray_array = _to_gray(rgb, gray_path, transform, crs_obj)

    if CLASSIFY:
        # Find mask
        mask_path = find_matching_mask(geotiff_path, mask_folder)
        with rasterio.open(mask_path) as src:
            mask_arr = src.read(1).astype(bool)  # True for vegetation pixels
        if debug:
            print(f"[rgb] Mask loaded: {mask_path}, shape={mask_arr.shape}")

        mask_arr = binary_erosion(mask_arr, structure=np.ones((3,3)))

        # Apply mask to grayscale
        gray_array = np.where(mask_arr, gray_array, np.nan)

    # --- Preserve original band descriptors ---
    index_bands = []
    if arr.shape[0] > 3:
        for i in range(3, arr.shape[0]):
            band_name = descs[i] if i < len(descs) else f"aux_band_{i}"
            index_bands.append((band_name, arr[i].astype(np.float32)))

    # Create metric stack
    basename = os.path.splitext(os.path.basename(geotiff_path))[0]
    out_path = os.path.join(out_folder, basename + "_rgb_metrics.tif")

    if os.path.exists(out_path):
        print(f"[rgb] Metrics already exist for {geotiff_path} at {out_path}")
        stack, names = load_existing_stack(out_path)
    else:
        stack, names = create_metric_stack(rgb, gray_array, index_bands, options)
        stack = normalize_stack(stack)

    # Save histogram plots.
    # TODO: check this for BUG.
    hist_folder = os.path.join(out_folder, "histograms")
    save_histograms(stack, names, hist_folder, basename)

    if stack.shape[0] == 0:
        if debug:
            print(f"[rgb] No metrics requested for {geotiff_path}")
        return

    # Optionally: perform interpolation of NaNs inside closed regions (fill holes)
    if use_gpu_interpolation:
        if debug:
            print("[rgb] Applying PyTorch interpolation within closed valid areas")

        stack = fill_holes(stack)

    # Save stack to out_folder
    safe_update_raster_bands(out_path, stack, names, transform, crs_obj, dtype=np.float32, debug=debug)
    if debug: print(f"[rgb] Saved metrics to {out_path}")

# Main method to create stack.
def create_metric_stack(rgb_arr: np.ndarray, gray_arr: np.ndarray, index_bands: list[Tuple], options: Dict) -> Tuple[np.ndarray, List[str]]:
    """
    Creates a metric stack for Sobel, Local Std, etc. based on the options provided.
    Metrics are computed in parallel threads.
    """
    bands = []
    names = []
    H, W = rgb_arr.shape[1], rgb_arr.shape[2]

    def _structure_tensor_orient():
        return compute_structure_tensor_orientation(gray_arr)[np.newaxis, ...], 'structure_tensor_orient'

    def _bounding_box_elongation():
        return compute_bounding_box_elongation(gray_arr, threshold=options.get('cc_threshold', 0.2),
                                               min_size=options.get('cc_min_size', 3))[
            np.newaxis, ...], 'bbox_elongation'

    def _local_variance():
        w = options.get('local_std_window', 5)
        return compute_local_variance(gray_arr, window_size=w)[np.newaxis, ...], f'local_variance_{w}'

    def _sobel_mag():
        print("[rgb] Computing Sobel magnitude")
        return compute_sobel_magnitude(rgb_arr, gray_arr)[np.newaxis, ...], 'sobel_mag'

    def _sobel_dir():
        print("[rgb] Computing Sobel direction")
        return compute_sobel_direction(rgb_arr, gray_arr)[np.newaxis, ...], 'sobel_dir'

    def _local_std():
        w = options.get('local_std_window', 5)
        print(f"[rgb] Computing local std window={w}")
        return compute_local_std(gray_arr, window_size=w)[np.newaxis, ...], f'local_std_{w}'

    def _cc_shape():
        thr = options.get('cc_threshold', 0.2)
        ms, mr = compute_cc_size_roundness(gray_arr, threshold=thr, min_size=options.get('cc_min_size', 5))
        return [(ms[np.newaxis, ...], 'cc_size'), (mr[np.newaxis, ...], 'cc_roundness')]

    with ThreadPoolExecutor(max_workers=4) as executor:
        future_map = {}
        if options.get('sobel', True):
            future_map[executor.submit(_sobel_mag)] = 'sobel_mag'
        if options.get('sobel_dir', True):
            future_map[executor.submit(_sobel_dir)] = 'sobel_dir'
        if options.get('local_std', True):
            future_map[executor.submit(_local_std)] = 'local_std'
        if options.get('cc_shape', True):
            future_map[executor.submit(_cc_shape)] = 'cc_shape'
        if options.get('structure_tensor', True):
            future_map[executor.submit(_structure_tensor_orient)] = 'structure_tensor'
        if options.get('bbox_elongation', True):
            future_map[executor.submit(_bounding_box_elongation)] = 'bbox_elongation'
        if options.get('local_variance', True):
            future_map[executor.submit(_local_variance)] = 'local_variance'

        for future in as_completed(future_map):
            result = future.result()
            # cc_shape returns a list of tuples
            if isinstance(result, list):
                for arr_band, name in result:
                    bands.append(arr_band)
                    names.append(name)
            else:
                arr_band, name = result
                bands.append(arr_band)
                names.append(name)

    # Add any index bands
    for band_name, band_arr in index_bands:
        bands.append(band_arr[np.newaxis, ...])
        names.append(band_name)

    if len(bands) == 0:
        return np.zeros((0, H, W), dtype=np.float32), []

    stack = np.vstack(bands)
    return stack.astype(np.float32), names

# Methods to calculated individual metrics.
def compute_structure_tensor_orientation(gray_arr: np.ndarray) -> np.ndarray:
    """
    Computes dominant orientation from the structure tensor.
    Returns angle in radians (-pi/2..pi/2).
    """
    Axx, Axy, Ayy = structure_tensor(gray_arr, sigma=1)
    # Avoid division by zero
    angle = 0.5 * np.arctan2(2 * Axy, Axx - Ayy)
    return angle.astype(np.float32)

def compute_bounding_box_elongation(gray_arr: np.ndarray, threshold: float = 0.2, min_size: int = 5) -> np.ndarray:
    """
    Computes bounding box elongation (major/minor axis ratio) for connected components
    """
    binary = gray_arr > threshold
    labeled = measure.label(binary, connectivity=2)
    props = measure.regionprops(labeled)
    H, W = gray_arr.shape
    elong_map = np.zeros((H, W), dtype=np.float32)
    for p in props:
        if p.area < min_size:
            continue
        coords = p.coords
        if p.minor_axis_length > 0:
            elong_map[coords[:,0], coords[:,1]] = p.major_axis_length / (p.minor_axis_length + 1e-9)
    return elong_map

def compute_local_variance(gray_arr: np.ndarray, window_size: int = 5) -> np.ndarray:
    """
    Computes local variance using a moving window
    """
    footprint = np.ones((window_size, window_size))
    return generic_filter(gray_arr, np.var, footprint=footprint, mode='mirror').astype(np.float32)

def compute_sobel_magnitude(rgb: np.ndarray, gray_arr: np.ndarray) -> np.ndarray:
    """
    Computes Sobel magnitude (edge magnitude).
    """

    gx = filters.sobel_h(gray_arr)
    gy = filters.sobel_v(gray_arr)
    magnitude = np.sqrt(gx**2 + gy**2)
    return magnitude

def compute_sobel_direction(rgb: np.ndarray, gray_arr: np.ndarray) -> np.ndarray:
    """
    Computes Sobel direction (gradient direction).
    """
    gx = filters.sobel_h(gray_arr)
    gy = filters.sobel_v(gray_arr)
    angle = np.arctan2(gy, gx)
    return angle

def compute_local_std(band: np.ndarray, window_size: int = 5) -> np.ndarray:
    """
    Computes the local standard deviation (texture metric).
    """
    def _std(values):
        return np.std(values)
    footprint = np.ones((window_size, window_size))
    out = generic_filter(band.astype(np.float32), _std, footprint=footprint, mode='mirror')
    return out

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

def create_metric_stack_seq(rgb_arr: np.ndarray, gray_arr: np.ndarray, index_bands: Dict[str, np.ndarray], options: Dict) -> Tuple[np.ndarray, List[str]]:
    """
    Creates a metric stack for Sobel, Local Std, etc. based on the options provided.
    """
    bands = []
    names = []
    H, W = rgb_arr.shape[1], rgb_arr.shape[2]

    if options.get('sobel', True):
        print("[rgb] Computing Sobel magnitude")
        bands.append(compute_sobel_magnitude(rgb_arr, gray_arr)[np.newaxis, ...])
        names.append('sobel_mag')
    if options.get('sobel_dir', True):
        print("[rgb] Computing Sobel direction")
        bands.append(compute_sobel_direction(rgb_arr, gray_arr)[np.newaxis, ...])
        names.append('sobel_dir')
    if options.get('local_std', True):
        w = options.get('local_std_window', 5)
        print(f"[rgb] Computing local std window={w}")
        bands.append(compute_local_std(_to_gray(rgb_arr, gray_arr), window_size=w)[np.newaxis, ...])
        names.append(f'local_std_{w}')
    if options.get('cc_shape', True):
        thr = options.get('cc_threshold', 0.2)
        ms, mr = compute_cc_size_roundness(gray_arr, threshold=thr, min_size=options.get('cc_min_size', 5))
        bands.append(ms[np.newaxis, ...])
        names.append('cc_size')
        bands.append(mr[np.newaxis, ...])
        names.append('cc_roundness')

    if index_bands:
        for key, arr in index_bands.items():
            bands.append(arr[np.newaxis, ...])
            names.append(key)

    if len(bands) == 0:
        return np.zeros((0, H, W), dtype=np.float32), []

    stack = np.vstack(bands)
    return stack.astype(np.float32), names

# Helper methods to save grayscale geotiffs
def _save_gray_as_geotiff(gray_array: np.ndarray, output_name: str, transform: rasterio.transform.Affine, crs: str):
    """
    Saves the grayscale array to GeoTIFF, including CRS, NaN value handling, and appropriate band name.
    """

    gray_array = np.where(gray_array == NODATA_VALUE, np.nan, gray_array)
    gray_array = LasToFileCreator.interpolate_nans_ground_values(gray_array, 5)

    nan_count = np.isnan(gray_array).sum()
    print(f"[gray] Remaining NaNs after interpolation: {nan_count}")

    gray_array = np.where(np.isnan(gray_array), NODATA_VALUE, gray_array)

    with rasterio.open(
            output_name,
            'w',
            driver='GTiff',
            height=gray_array.shape[0],
            width=gray_array.shape[1],
            count=1,
            dtype=gray_array.dtype,
            crs=crs,
            transform=transform,
            nodata=NODATA_VALUE
    ) as dst:
        dst.write(gray_array, 1)  # write band 1
        dst.update_tags(1, description="Grayscale (normalized)")

    print(f"Grayscale saved to: {output_name}")
    return output_name

def _to_gray(rgb: np.ndarray, gray_path: str, transform: rasterio.transform.Affine, crs: str) -> np.ndarray:
    """
    Converts RGB to grayscale, saves to a GeoTIFF if not already done, and returns the grayscale array.
    """
    if os.path.exists(gray_path):
        with rasterio.open(gray_path) as src:
            return src.read(1)  # Return the already saved grayscale

    r = rgb[0].astype(np.float32)
    g = rgb[1].astype(np.float32)
    b = rgb[2].astype(np.float32)
    gray = 0.2989 * r + 0.5870 * g + 0.1140 * b
    gray = (gray - gray.min()) / (gray.max() - gray.min() + 1e-9)

    # Save grayscale to GeoTIFF
    path = _save_gray_as_geotiff(gray, gray_path, transform, crs)
    return gray
