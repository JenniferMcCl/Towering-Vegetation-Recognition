import os
import re
import glob
from typing import Optional, Tuple, List
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.features import rasterize
from shapely.geometry import shape, mapping
from shapely.ops import unary_union
import json
from tqdm import tqdm
from math import atan2, degrees
from joblib import Parallel, delayed

from scipy.ndimage import binary_dilation
from rasterio.transform import from_origin

# ---------- CONFIG ----------
DILATION_ITERS_DEFAULT = 1
WATERSHED_SCALE_MIN = 0.0   # scaled min (you can change)
WATERSHED_SCALE_MAX = 1.0   # scaled max (you can change)
# ----------------------------

def extract_id_from_fname(fname: str) -> str:
    """Extract id token like '541_5928' from filenames that are '1km_541_5928_*'"""
    base = os.path.splitext(os.path.basename(fname))[0]
    parts = base.split("_")
    # fallback if naming differs
    if len(parts) >= 3 and parts[0].startswith("1km"):
        return parts[1] + "_" + parts[2]
    # try first three parts as fallback
    return "_".join(parts[:3])

def _safe_assign_band(band: np.ndarray, mask: np.ndarray, value: float):
    """
    Assign 'value' to band where mask==1 and band is still zero.
    This avoids overwriting previously assigned small polygons by later features.
    """
    assign_loc = (mask == 1) & (band == 0)
    if np.any(assign_loc):
        band[assign_loc] = value
    return band


def _dilate_mask(mask: np.ndarray, iterations: int = 1):
    """
    Binary dilation of a mask (mask is 0/1). Returns dilated mask (0/1).
    """
    if iterations <= 0:
        return mask
    struct = np.ones((3, 3), dtype=bool)
    dil = binary_dilation(mask.astype(bool), structure=struct, iterations=iterations)
    return dil.astype(np.uint8)


def create_metrics(tile_id: str,
                   poly_file: str,
                   line_file: str,
                   watershed_file: str,
                   mask_folder: str,
                   output_folder: str,
                   dilation_iters: int = DILATION_ITERS_DEFAULT,
                   scale_watershed: bool = True,
                   debug: bool = True):
    """
    Create per-tile rasterized vector metrics:
    Output bands (indexed 0..10):
      0: polygon_area_m2
      1: polygon_point_count
      2: polygon_length_m  (if applicable, else 0) -- kept for compatibility (was polygon_length previously)
      3: polygon_width_bb_m
      4: line_length_m
      5: line_orientation_deg
      6: mask_polygon (0/1)
      7: mask_line (0/1)
      8: watershed_area_m2
      9: watershed_height_scaled (0..1 by default)
     10: mask_watershed (0/1)

    Note: polygon_point_count expects property 'point_count' to exist in polygon geojson features.
    """

    if debug:
        print(f"[INFO] Start processing tile {tile_id}")

    # Check mask template
    mask_path = os.path.join(mask_folder, f"1km_{tile_id}_norm_mask.tif")
    if not os.path.exists(mask_path):
        print(f"[WARN] mask file not found for {tile_id}: {mask_path}")
        return

    with rasterio.open(mask_path) as src:
        transform = src.transform
        crs = src.crs
        width = src.width
        height = src.height
        if debug:
            print(f"[DEBUG] mask loaded: {mask_path}  size={width}x{height}  crs={crs}")

    # Prepare bands (11)
    bands = np.zeros((11, height, width), dtype=np.float32)

    # --- POLYGONS (main polygons) ---
    try:
        with open(poly_file, 'r') as f:
            poly_gj = json.load(f)
        poly_feats = poly_gj.get('features', [])
        if debug:
            print(f"[DEBUG] {len(poly_feats)} polygons loaded from {poly_file}")
    except Exception as e:
        print(f"[ERROR] reading polygon file {poly_file}: {e}")
        return

    polygons = []
    areas = []
    point_counts = []
    widths = []
    heights_arr = []
    # polygon_length field previously used in other code; keep 0 if not used
    polygon_lengths = []

    for feat in poly_feats:
        geom = shape(feat['geometry'])
        polygons.append(geom)
        areas.append(float(geom.area))
        # point_count may be missing -> fallback to 0
        pc = feat.get('properties', {}).get('point_count', 0)
        point_counts.append(float(pc))
        minx, miny, maxx, maxy = geom.bounds
        widths.append(float(maxx - minx))
        heights_arr.append(float(maxy - miny))
        # polygon length: use max axis from bounding box as length
        polygon_lengths.append(float(max(maxx - minx, maxy - miny)))

    # Rasterize polygon mask once
    if len(polygons) > 0:
        if debug: print("[DEBUG] Rasterizing polygon mask")
        poly_mask = rasterize([(p, 1) for p in polygons],
                               out_shape=(height, width),
                               transform=transform,
                               fill=0,
                               dtype=np.uint8)
        # dilate mask to avoid lost small polygons
        poly_mask = _dilate_mask(poly_mask, iterations=dilation_iters)
        bands[6] = poly_mask.astype(np.float32)

        # Burn values: iterate polygons but assign where band is still zero (first-wins)
        area_band = np.zeros((height, width), dtype=np.float32)
        pc_band = np.zeros((height, width), dtype=np.float32)
        width_band = np.zeros((height, width), dtype=np.float32)
        height_band = np.zeros((height, width), dtype=np.float32)
        length_band_poly = np.zeros((height, width), dtype=np.float32)

        if debug: print("[DEBUG] Burning polygon attributes into bands (safe assignment)")
        for i, geom in enumerate(polygons):
            mask_i = rasterize([(geom, 1)], out_shape=(height, width), transform=transform, fill=0, dtype=np.uint8)
            if dilation_iters > 0:
                mask_i = _dilate_mask(mask_i, iterations=dilation_iters)
            # assign only where band is still zero (avoid overwriting)
            area_band = _safe_assign_band(area_band, mask_i, areas[i])
            pc_band = _safe_assign_band(pc_band, mask_i, point_counts[i])
            width_band = _safe_assign_band(width_band, mask_i, widths[i])
            height_band = _safe_assign_band(height_band, mask_i, heights_arr[i])
            length_band_poly = _safe_assign_band(length_band_poly, mask_i, polygon_lengths[i])

        # store into bands (we chose layout to be compatible with previous)
        bands[0] = area_band
        bands[1] = pc_band
        bands[2] = length_band_poly
        bands[3] = width_band

    else:
        if debug:
            print("[DEBUG] No polygons found - polygon bands remain zero")

    # --- LINES ---
    try:
        with open(line_file, 'r') as f:
            line_gj = json.load(f)
        line_feats = line_gj.get('features', [])
        if debug:
            print(f"[DEBUG] {len(line_feats)} lines loaded from {line_file}")
    except Exception as e:
        print(f"[ERROR] reading line file {line_file}: {e}")
        return

    lines = []
    line_lengths = []
    orientations = []
    for feat in line_feats:
        geom = shape(feat['geometry'])
        lines.append(geom)
        line_lengths.append(float(geom.length))
        # compute orientation from endpoints (fallback if multi-segment)
        try:
            coords = list(geom.coords)
            dx = coords[-1][0] - coords[0][0]
            dy = coords[-1][1] - coords[0][1]
            angle_deg = float(degrees(atan2(dy, dx)))
        except Exception:
            angle_deg = 0.0
        orientations.append(angle_deg)

    if len(lines) > 0:
        if debug: print("[DEBUG] Rasterizing line mask")
        line_mask = rasterize([(l, 1) for l in lines], out_shape=(height, width), transform=transform, fill=0, dtype=np.uint8)
        line_mask = _dilate_mask(line_mask, iterations=dilation_iters)
        bands[7] = line_mask.astype(np.float32)

        length_band = np.zeros((height, width), dtype=np.float32)
        orient_band = np.zeros((height, width), dtype=np.float32)
        if debug: print("[DEBUG] Burning line attributes into bands (safe assignment)")
        for i, geom in enumerate(lines):
            mask_i = rasterize([(geom, 1)], out_shape=(height, width), transform=transform, fill=0, dtype=np.uint8)
            if dilation_iters > 0:
                mask_i = _dilate_mask(mask_i, iterations=dilation_iters)
            length_band = _safe_assign_band(length_band, mask_i, line_lengths[i])
            orient_band = _safe_assign_band(orient_band, mask_i, orientations[i])
        bands[4] = length_band
        bands[5] = orient_band
    else:
        if debug: print("[DEBUG] No lines found - line bands remain zero")

    # --- WATERSHED polygons (additional folder) ---
    if watershed_file is not None and os.path.exists(watershed_file):
        try:
            with open(watershed_file, 'r') as f:
                wat_gj = json.load(f)
            wat_feats = wat_gj.get('features', [])
            if debug:
                print(f"[DEBUG] {len(wat_feats)} watershed polygons loaded from {watershed_file}")
        except Exception as e:
            print(f"[ERROR] reading watershed file {watershed_file}: {e}")
            wat_feats = []

        wat_polys = []
        wat_areas = []
        wat_heights = []
        for feat in wat_feats:
            geom = shape(feat['geometry'])
            wat_polys.append(geom)
            wat_areas.append(float(geom.area))
            # property name 'height' as in your example
            h = feat.get('properties', {}).get('height', None)
            if h is None:
                h = 0.0
            wat_heights.append(float(h))

        if len(wat_polys) > 0:
            if debug: print("[DEBUG] Rasterizing watershed mask")
            wat_mask = rasterize([(p, 1) for p in wat_polys], out_shape=(height, width), transform=transform, fill=0, dtype=np.uint8)
            wat_mask = _dilate_mask(wat_mask, iterations=dilation_iters)
            bands[10] = wat_mask.astype(np.float32)  # mask_watershed

            # burn values safely
            wat_area_band = np.zeros((height, width), dtype=np.float32)
            wat_height_band_raw = np.zeros((height, width), dtype=np.float32)
            if debug: print("[DEBUG] Burning watershed attributes")
            for i, geom in enumerate(wat_polys):
                mask_i = rasterize([(geom, 1)], out_shape=(height, width), transform=transform, fill=0, dtype=np.uint8)
                if dilation_iters > 0:
                    mask_i = _dilate_mask(mask_i, iterations=dilation_iters)
                wat_area_band = _safe_assign_band(wat_area_band, mask_i, wat_areas[i])
                wat_height_band_raw = _safe_assign_band(wat_height_band_raw, mask_i, wat_heights[i])

            # Scale watershed heights into a normalized range if requested
            if scale_watershed:
                # simple min-max scaling to [WATERSHED_SCALE_MIN, WATERSHED_SCALE_MAX]
                valid_vals = wat_height_band_raw[wat_height_band_raw > 0.0]
                if valid_vals.size > 0:
                    vmin = float(valid_vals.min())
                    vmax = float(valid_vals.max())
                    if vmax > vmin:
                        scaled = (wat_height_band_raw - vmin) / (vmax - vmin)
                        scaled = scaled * (WATERSHED_SCALE_MAX - WATERSHED_SCALE_MIN) + WATERSHED_SCALE_MIN
                    else:
                        scaled = np.where(wat_height_band_raw > 0.0, 0.5 * (WATERSHED_SCALE_MIN + WATERSHED_SCALE_MAX), 0.0)
                else:
                    scaled = np.zeros_like(wat_height_band_raw)
                bands[9] = scaled.astype(np.float32)
            else:
                bands[9] = wat_height_band_raw.astype(np.float32)

            bands[8] = wat_area_band.astype(np.float32)
        else:
            if debug: print("[DEBUG] No watershed polygons found - watershed bands remain zero")
    else:
        if debug:
            print(f"[DEBUG] No watershed file provided or not found for {tile_id}")

    # --- Final checks and save ---
    out_file = os.path.join(output_folder, f"{tile_id}_vector_metrics.tif")
    os.makedirs(output_folder, exist_ok=True)

    # sanity: if everything is zeros, warn
    if np.all(bands == 0):
        print(f"[WARN] All bands are zero for tile {tile_id} — check inputs (poly/line/watershed) and CRS/bounds")

    # write
    if debug:
        print(f"[INFO] Writing output to {out_file}")
    with rasterio.open(out_file, 'w', driver='GTiff',
                       height=height, width=width, count=bands.shape[0],
                       dtype=bands.dtype, crs=crs, transform=transform) as dst:
        dst.write(bands)

    if debug:
        print(f"[INFO] Finished tile {tile_id} -> {out_file}")


def rasterize_vector_metrics(polygon_folder: str,
                             line_folder: str,
                             watershed_folder: str,
                             mask_folder: str,
                             output_folder: str,
                             n_jobs: int = 16,
                             dilation_iters: int = DILATION_ITERS_DEFAULT,
                             scale_watershed: bool = True):
    """
    Parallel driver over the folder contents. Matches files by tile id and dispatches create_metrics.
    """

    # collect files
    poly_files = glob.glob(os.path.join(polygon_folder, "*.geojson"))
    line_files = glob.glob(os.path.join(line_folder, "*.geojson"))
    wat_files = glob.glob(os.path.join(watershed_folder, "*.geojson"))

    poly_map = {extract_id_from_fname(p): p for p in poly_files}
    line_map = {extract_id_from_fname(l): l for l in line_files}
    wat_map = {extract_id_from_fname(w): w for w in wat_files}

    # iterate tiles present in polygon folder
    tile_ids = sorted(poly_map.keys())
    if len(tile_ids) == 0:
        print("[WARN] No polygon files found in polygon_folder")
        return

    # Build tasks list
    tasks = []
    for tid in tile_ids:
        poly_file = poly_map[tid]
        line_file = line_map.get(tid, None)
        wat_file = wat_map.get(tid, None)
        tasks.append((tid, poly_file, line_file, wat_file))

    # run sequentially or parallel depending on n_jobs
    if n_jobs is None or n_jobs <= 1:
        for tid, poly_file, line_file, wat_file in tasks:
            create_metrics(tid, poly_file, line_file, wat_file, mask_folder, output_folder,
                           dilation_iters=dilation_iters, scale_watershed=scale_watershed, debug=True)
    else:
        # use joblib for parallel execution (lighter weight)
        from joblib import Parallel, delayed
        Parallel(n_jobs=n_jobs)(
            delayed(create_metrics)(tid, poly_file, line_file, wat_file, mask_folder, output_folder,
                                    dilation_iters, scale_watershed, True)
            for tid, poly_file, line_file, wat_file in tasks
        )

    print("[INFO] All tiles processed.")

