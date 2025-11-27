#--------------------------------------------------------------------------------------------------------------------------------
# Name:        vector_results_to_raster
# Purpose:     Rasterize polygon/line/watershed GeoJSONs into a multi-band GeoTIFF
#              with strict band ordering and robust nodata handling.
#
# Author:      jennifer.mcclelland
#
# Created:     2025
# Copyright:   (c) jennifer.mcclelland 2025
#
#--------------------------------------------------------------------------------------------------------------------------------

import os
import glob
import json
from typing import Optional, Tuple
import matplotlib

import geopandas as gpd
import numpy as np
from math import atan2, degrees

import rasterio
from rasterio.features import rasterize
from shapely.geometry import shape, Polygon

from scipy.ndimage import binary_dilation, distance_transform_edt

# Internal imports from utils
from dl_modules.io_utils import normalize_stack, save_histograms, safe_update_raster_bands

DILATION_ITERS_DEFAULT = 1
CUSTOM_NODATA = -32768

BAND_NAMES = [
    "polygon_area_m2", "polygon_point_count", "polygon_length_m", "polygon_width_bb_m",
    "line_length_m", "line_orientation_deg", "mask_polygon", "mask_line",
    "watershed_area_m2", "watershed_height_scaled", "mask_watershed", "cl_area_m2", "cl_point_count", "cl_length_m",
    "cl_width_m", "cl_mask", "cl_z_min", "cl_z_max", "cl_z_mean", "cl_z_range"]

TOTAL_AMOUNT_BANDS = 20

# Main function to rasterize the given vector data
def compute_vector_based_metrics(n_jobs: int,
                                 polygon_folder: str,
                                 line_folder: str,
                                 watershed_folder: str,
                                 classified_folder: str,
                                 mask_folder: str,
                                 output_folder: str,
                                 dilation_iters: int = DILATION_ITERS_DEFAULT,
                                 scale_watershed: bool = True,
                                 nodata_value: float = CUSTOM_NODATA):
    """
    Parallel driver over the folder contents. Matches files by tile id and dispatches create_metrics.
    """

    poly_files = glob.glob(os.path.join(polygon_folder, "*.geojson"))
    line_files = glob.glob(os.path.join(line_folder, "*.geojson"))
    wat_files = glob.glob(os.path.join(watershed_folder, "*.geojson"))
    class_files = glob.glob(os.path.join(classified_folder, "*.geojson"))

    poly_map = {_extract_id_from_fname(p): p for p in poly_files}
    line_map = {_extract_id_from_fname(l): l for l in line_files}
    wat_map = {_extract_id_from_fname(w): w for w in wat_files}
    class_map = {_extract_id_from_fname(w): w for w in class_files}

    tile_ids = sorted(poly_map.keys())
    if len(tile_ids) == 0:
        print("[WARN] No polygon files found in polygon_folder")
        return

    tasks = []
    for tid in tile_ids:
        poly_file = poly_map[tid]
        line_file = line_map.get(tid, None)
        wat_file = wat_map.get(tid, None)
        class_file = class_map.get(tid, None)
        tasks.append((tid, poly_file, line_file, wat_file, class_file))

    # simple sequential or joblib parallel
    if n_jobs is None or n_jobs <= 1:
        for tid, poly_file, line_file, wat_file, class_file in tasks:
            create_metric_stack(tid, poly_file, line_file, wat_file, class_file, mask_folder, output_folder,
                                dilation_iters=dilation_iters, scale_watershed=scale_watershed,
                                nodata_value=nodata_value, debug=True)
    else:
        from joblib import Parallel, delayed
        Parallel(n_jobs=n_jobs)(
            delayed(create_metric_stack)(tid, poly_file, line_file, wat_file, class_file, mask_folder, output_folder,
                                         dilation_iters, scale_watershed, nodata_value, True)
            for tid, poly_file, line_file, wat_file, class_file in tasks
        )

    print("[VEC] All tiles processed.")

# Main method to create stack.
def create_metric_stack(tile_id: str,
                        poly_file: str,
                        line_file: Optional[str],
                        watershed_file: Optional[str],
                        class_file: Optional[str],
                        mask_folder: str,
                        output_folder: str,
                        dilation_iters: int = DILATION_ITERS_DEFAULT,
                        scale_watershed: bool = True,
                        nodata_value: float = np.nan,
                        debug: bool = True):

    if debug:
        print(f"[VEC] Processing tile {tile_id}")

    out_file = os.path.join(output_folder, f"{tile_id}_vector_metrics.tif")
    if os.path.exists(out_file):
        print(f"[VEC] Tile {tile_id} already processed as {out_file}.")
        return

    mask_path = os.path.join(mask_folder, f"1km_{tile_id}_norm_mask.tif")
    if not os.path.exists(mask_path):
        print(f"[WARN] Mask not found for {tile_id}")
        return

    with rasterio.open(mask_path) as src:
        transform, crs = src.transform, src.crs
        height, width = src.height, src.width

    bands = np.full((TOTAL_AMOUNT_BANDS, height, width), nodata_value, dtype=np.float32)

    # process each vector type
    if poly_file and os.path.exists(poly_file):
        bands = _process_polygons(poly_file, bands, transform, (height, width), dilation_iters, nodata_value, debug)
    if line_file and os.path.exists(line_file):
        bands = _process_lines(line_file, bands, transform, (height, width), dilation_iters, nodata_value, debug)
    if watershed_file and os.path.exists(watershed_file):
        bands = _process_watersheds(watershed_file, bands, transform, (height, width), dilation_iters, nodata_value, scale_watershed, debug)
    if class_file and os.path.exists(class_file):
        bands = _process_classified(class_file, bands, transform, (height, width), nodata_value, debug)

    write_bands = normalize_stack(bands)

    os.makedirs(output_folder, exist_ok=True)

    hist_folder = os.path.join(output_folder, "histograms")
    matplotlib.use('Agg')
    save_histograms(write_bands, BAND_NAMES, hist_folder, tile_id)

    safe_update_raster_bands(out_file, write_bands, BAND_NAMES, transform, crs, dtype=np.float32, debug=debug, use_gpu_interp=False)

    if debug:
        print(f"[VEC] Finished tile {tile_id}")
    return out_file

# Methods to rasterize the given types
def _process_polygons(poly_file, bands, transform, shape, dilation_iters, nodata_value, debug):
    """
        Rasterize HDBSCAN generated polygons from GeoJSON and fill bands 0, 1-3, 6:
            0: area_m2
            1: medium point count
            2: medium length
            3: medium width
            6: mask
    """

    geoms, props_list = _load_geojson(poly_file)
    if not geoms:
        return bands
    id_map, mask = _rasterize_and_fill(geoms, transform, shape, dilation_iters)

    n = len(geoms)
    areas, point_counts, widths, heights, lengths = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for i, (geom, props) in enumerate(zip(geoms, props_list)):
        areas[i] = float(geom.area)
        point_counts[i] = float(props.get('point_count', props.get('pointCount', 0)))
        w, h = _polygon_oriented_dims(geom)
        widths[i], heights[i] = w, h
        lengths[i] = max(w, h)

    valid = id_map > 0
    idxs = id_map[valid].astype(np.int64) - 1
    bands[0, valid] = areas[idxs]
    bands[1, valid] = point_counts[idxs]
    bands[2, valid] = lengths[idxs]
    bands[3, valid] = widths[idxs]
    bands[6] = mask.astype(np.float32)
    return bands

def _process_lines(line_file, bands, transform, shape, dilation_iters, nodata_value, debug):

    """
        Rasterize lines from GeoJSON and fill bands 4, 5 and 7:
            4: line length
            5: line orientation
            7: mask
    """

    geoms, props_list = _load_geojson(line_file)
    if not geoms:
        return bands
    id_map, mask = _rasterize_and_fill(geoms, transform, shape, dilation_iters)
    n = len(geoms)
    lengths, orientations = np.zeros(n), np.zeros(n)
    for i, geom in enumerate(geoms):
        lengths[i] = float(geom.length)
        try:
            if geom.geom_type == "LineString":
                coords = list(geom.coords)
                dx, dy = coords[-1][0] - coords[0][0], coords[-1][1] - coords[0][1]
                orientations[i] = degrees(atan2(dy, dx))
            elif geom.geom_type == "MultiLineString":
                longest = max(geom.geoms, key=lambda p: p.length)
                coords = list(longest.coords)
                dx, dy = coords[-1][0] - coords[0][0], coords[-1][1] - coords[0][1]
                orientations[i] = degrees(atan2(dy, dx))
        except Exception:
            orientations[i] = 0.0
    valid = id_map > 0
    idxs = id_map[valid].astype(np.int64) - 1
    bands[4, valid] = lengths[idxs]
    bands[5, valid] = orientations[idxs]
    bands[7] = mask.astype(np.float32)
    return bands

def _process_watersheds(wat_file, bands, transform, shape, dilation_iters, nodata_value, scale_heights, debug):
    """
        Rasterize watershed polygons from GeoJSON and fill the 3 intermediate bands:
            8: area_m2
            9: medium height
            10: mask
    """

    geoms, props_list = _load_geojson(wat_file)
    if not geoms:
        return bands
    id_map, mask = _rasterize_and_fill(geoms, transform, shape, dilation_iters)
    n = len(geoms)
    areas, heights = np.zeros(n), np.zeros(n)
    for i, (geom, props) in enumerate(zip(geoms, props_list)):
        areas[i] = float(geom.area)
        heights[i] = float(props.get('height', props.get('elevation', 0.0)))
    valid = id_map > 0
    idxs = id_map[valid].astype(np.int64) - 1
    wat_area_band = np.full(shape, nodata_value, dtype=np.float32)
    wat_height_band = np.full(shape, nodata_value, dtype=np.float32)
    wat_area_band[valid] = areas[idxs]
    wat_height_band[valid] = heights[idxs]
    if scale_heights:
        wat_height_band = _fill_mask_nearest(wat_height_band, nodata_value)
        valid_mask = wat_height_band != nodata_value
        vals = wat_height_band[valid_mask]
        if vals.size > 0:
            vmin, vmax = vals.min(), vals.max()
            if vmax > vmin:
                wat_height_band[valid_mask] = (wat_height_band[valid_mask] - vmin) / (vmax - vmin)
            else:
                wat_height_band[valid_mask] = 0.5
    bands[8, valid] = wat_area_band[valid]
    bands[9, valid] = wat_height_band[valid]
    bands[10] = mask.astype(np.float32)
    return bands

def _process_classified(poly_file, bands, transform, shape, nodata_value,
                        debug=False, min_area=1.5, max_area=62500.0):
    """
    Rasterize classified polygons from GeoJSON and fill the last 5 bands:
        11: classified_area_m2
        12: classified_point_count
        13: classified_length_m
        14: classified_width_m
        15: mask_classified

    Ensures:
      - No initialization with 0 (uses nodata_value instead)
      - Ignores polygons smaller than min_area
      - When overlaps occur, larger polygon dominates
    """

    gdf = gpd.read_file(poly_file)
    if gdf.empty:
        if debug:
            print(f"No polygons found in {poly_file}")
        return bands

    # Filter by area.
    # Remove polygons that are very small and very large to exclude extrem results.
    gdf["area"] = gdf.geometry.area
    gdf = gdf[gdf["area"] >= min_area].reset_index(drop=True)
    gdf = gdf[gdf["area"] < max_area].reset_index(drop=True)
    if gdf.empty:
        if debug:
            print(f"All polygons smaller than {min_area} filtered out.")
        return bands

    # Sort by ascending area so larger polygons win.
    gdf = gdf.sort_values(by="area", ascending=True).reset_index(drop=True)

    n = len(gdf)
    if debug:
        print(f"[VEC] Processing {n} polygons from {poly_file}")

    areas = gdf["area"].values.astype(np.float32)
    point_counts = gdf.get("point_count", np.zeros(n, dtype=np.float32)).astype(np.float32)
    class_ids = gdf.get("class_id", np.full(n, nodata_value, dtype=np.float32)).astype(np.float32)
    z_min = gdf.get("z_min", np.full(n, nodata_value, dtype=np.float32)).astype(np.float32)
    z_max = gdf.get("z_max", np.full(n, nodata_value, dtype=np.float32)).astype(np.float32)
    z_mean = gdf.get("z_mean", np.full(n, nodata_value, dtype=np.float32)).astype(np.float32)
    z_range = gdf.get("z_range", np.full(n, nodata_value, dtype=np.float32)).astype(np.float32)

    # Compute oriented bounding box dimensions
    widths = np.empty(n, dtype=np.float32)
    heights = np.empty(n, dtype=np.float32)
    lengths = np.empty(n, dtype=np.float32)
    for i, geom in enumerate(gdf.geometry):
        w, h = _polygon_oriented_dims(geom)
        widths[i], heights[i], lengths[i] = w, h, max(w, h)

    # Rasterize polygons — largest first, do not overwrite existing pixels
    shapes = [(geom, i) for i, geom in enumerate(gdf.geometry)]

    id_map = rasterize(
        shapes,
        out_shape=shape,
        transform=transform,
        fill=nodata_value,
        dtype=np.float32,
        merge_alg=rasterio.enums.MergeAlg.replace  # keep first written (largest)
    )
    mask = (id_map != nodata_value).astype(np.float32)
    valid = id_map != nodata_value
    idxs = id_map[valid].astype(np.int64)

    # Assign metrics
    bands[11, valid] = areas[idxs]
    bands[12, valid] = point_counts[idxs]
    bands[13, valid] = lengths[idxs]
    bands[14, valid] = widths[idxs]
    bands[15, :, :] = mask
    bands[16, valid] = z_min[idxs]
    bands[17, valid] = z_max[idxs]
    bands[18, valid] = z_mean[idxs]
    bands[19, valid] = z_range[idxs]

    if debug:
        print(f"[VEC] Rasterized {np.sum(valid)} classified pixels from {poly_file}")

    return bands

def _extract_id_from_fname(fname: str) -> str:
    base = os.path.splitext(os.path.basename(fname))[0]
    parts = base.split("_")
    if len(parts) >= 3 and parts[0].startswith("1km"):
        return parts[1] + "_" + parts[2]
    return "_".join(parts[:3])

def _dilate_mask(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
    if iterations <= 0:
        return mask
    struct = np.ones((3, 3), dtype=bool)
    return binary_dilation(mask.astype(bool), structure=struct, iterations=iterations).astype(np.uint8)

def _fill_mask_nearest(values: np.ndarray, nodata_value: float) -> np.ndarray:

    if np.isnan(nodata_value):
        valid_mask = ~np.isnan(values)
    else:
        valid_mask = values != nodata_value

    if np.any(valid_mask):
        distances, indices = distance_transform_edt(~valid_mask, return_indices=True)
        filled = values[indices[0], indices[1]]
        filled[valid_mask] = values[valid_mask]
        return filled

    return values.copy()

def _polygon_oriented_dims(geom: Polygon) -> Tuple[float, float]:

    if geom is None:
        return 0.0, 0.0
    if geom.geom_type == "MultiPolygon":
        geom = max(list(geom.geoms), key=lambda g: g.area, default=None)
        if geom is None:
            return 0.0, 0.0
    if not isinstance(geom, Polygon):
        return 0.0, 0.0
    try:
        mrr = geom.minimum_rotated_rectangle
        coords = list(mrr.exterior.coords)
        edge_lengths = [((coords[i + 1][0] - coords[i][0]) ** 2 + (coords[i + 1][1] - coords[i][1]) ** 2) ** 0.5 for i in range(4)]
        w, h = min(edge_lengths[:2]), max(edge_lengths[:2])
        return float(w), float(h)
    except Exception:
        minx, miny, maxx, maxy = geom.bounds
        return float(maxx - minx), float(maxy - miny)

def _load_geojson(file_path: str):
    try:
        with open(file_path, 'r') as f:
            gj = json.load(f)
        feats = gj.get('features', [])
        geoms = []
        props_list = []
        for feat in feats:
            try:
                geom = shape(feat.get('geometry'))
                if geom is None:
                    continue
                geoms.append(geom)
                props_list.append(feat.get('properties', {}))
            except Exception:
                continue
        return geoms, props_list
    except Exception as e:
        print(f"[ERROR] reading {file_path}: {e}")
        return [], []

def _rasterize_and_fill(geoms, transform, shape, dilation_iters: int = 0):
    if not geoms:
        return np.zeros(shape, dtype=np.int32), np.zeros(shape, dtype=bool)
    n = len(geoms)
    shapes_for_raster = [(geoms[i], i + 1) for i in range(n - 1, -1, -1)]
    try:
        id_map = rasterize(shapes_for_raster, out_shape=shape, transform=transform, fill=0, dtype=np.int32)
    except Exception as e:
        print(f"[WARN] rasterization failed: {e}")
        id_map = np.zeros(shape, dtype=np.int32)
    base_mask = id_map > 0

    if dilation_iters > 0:
        dilated_mask = _dilate_mask(base_mask.astype(np.uint8), iterations=dilation_iters).astype(bool)

        # fill dilated pixels by nearest
        distances, nearest_idx = distance_transform_edt(~base_mask, return_indices=True)
        nearest_y, nearest_x = nearest_idx[0], nearest_idx[1]
        nearest_ids = id_map[nearest_y, nearest_x]
        fill_loc = dilated_mask & (~base_mask)
        if np.any(fill_loc):
            id_map[fill_loc] = nearest_ids[fill_loc]
        return id_map, dilated_mask
    return id_map, base_mask

