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

def polygon_oriented_dims(geom):
    """
    Compute oriented width and height of a polygon using PCA.
    Returns (width, height) along principal axes.
    """
    coords = np.array(geom.exterior.coords)
    # center the points
    coords_centered = coords - coords.mean(axis=0)
    # covariance and eigen decomposition
    cov = np.cov(coords_centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # eigvals sorted ascending, so width = sqrt(larger), height = sqrt(smaller)
    width = np.sqrt(eigvals[1]) * 2  # factor 2 because eigvals are var, not full range
    height = np.sqrt(eigvals[0]) * 2
    return float(width), float(height)

def create_metrics(tile_id: str,
                   poly_file: str,
                   line_file: Optional[str],
                   watershed_file: Optional[str],
                   mask_folder: str,
                   output_folder: str,
                   dilation_iters: int = DILATION_ITERS_DEFAULT,
                   scale_watershed: bool = True,
                   nodata_value: float = np.nan,
                   debug: bool = True):
    """
    Create per-tile rasterized vector metrics with proper band order and nodata handling.
    Band order:
      1: polygon_area_m2
      2: polygon_point_count
      3: polygon_length_m
      4: polygon_width_bb_m
      5: line_length_m
      6: line_orientation_deg
      7: mask_polygon
      8: mask_line
      9: watershed_area_m2
      10: watershed_height_scaled
      11: mask_watershed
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

    # Prepare bands with nodata
    bands = np.full((11, height, width), nodata_value, dtype=np.float32)

    # --- POLYGONS ---
    try:
        with open(poly_file, 'r') as f:
            poly_gj = json.load(f)
        poly_feats = poly_gj.get('features', [])
        if debug:
            print(f"[DEBUG] {len(poly_feats)} polygons loaded from {poly_file}")
    except Exception as e:
        print(f"[ERROR] reading polygon file {poly_file}: {e}")
        poly_feats = []

    if poly_feats:
        polygons, areas, point_counts, widths, heights_arr, polygon_lengths = [], [], [], [], [], []
        for feat in poly_feats:
            geom = shape(feat['geometry'])
            polygons.append(geom)
            areas.append(float(geom.area))
            w, h = polygon_oriented_dims(geom)
            widths.append(w)
            heights_arr.append(h)
            polygon_lengths.append(max(w, h))

        # Rasterize polygon mask
        poly_mask = rasterize([(p, 1) for p in polygons],
                               out_shape=(height, width),
                               transform=transform,
                               fill=0,
                               dtype=np.uint8)
        poly_mask = _dilate_mask(poly_mask, iterations=dilation_iters)
        bands[6] = poly_mask.astype(np.float32)

        # Burn polygon attributes
        def burn_polygon_attr(attr_list, band_idx):
            band = np.full((height, width), nodata_value, dtype=np.float32)
            for geom, val in zip(polygons, attr_list):
                # handle MultiPolygon
                geoms_to_raster = [geom]
                if geom.geom_type == "MultiPolygon":
                    geoms_to_raster = list(geom.geoms)
                for g in geoms_to_raster:
                    mask_i = rasterize([(g, 1)], out_shape=(height, width),
                                       transform=transform, fill=0, dtype=np.uint8)
                    if dilation_iters > 0:
                        mask_i = _dilate_mask(mask_i, iterations=dilation_iters)
                    # use val, not attr_list[i]
                    band = _safe_assign_band(band, mask_i, val)
            bands[band_idx] = band

        burn_polygon_attr(areas, 0)
        burn_polygon_attr(point_counts, 1)
        burn_polygon_attr(polygon_lengths, 2)
        burn_polygon_attr(widths, 3)
    else:
        if debug: print("[DEBUG] No polygons found")

    # --- LINES ---
    if line_file is not None and os.path.exists(line_file):
        try:
            with open(line_file, 'r') as f:
                line_gj = json.load(f)
            line_feats = line_gj.get('features', [])
            if debug:
                print(f"[DEBUG] {len(line_feats)} lines loaded from {line_file}")
        except Exception as e:
            print(f"[ERROR] reading line file {line_file}: {e}")
            line_feats = []

        if line_feats:
            lines, line_lengths, orientations = [], [], []
            for feat in line_feats:
                geom = shape(feat['geometry'])
                lines.append(geom)
                line_lengths.append(float(geom.length))
                # orientation from endpoints
                try:
                    coords = list(geom.coords)
                    dx = coords[-1][0] - coords[0][0]
                    dy = coords[-1][1] - coords[0][1]
                    orientations.append(float(degrees(atan2(dy, dx))))
                except Exception:
                    orientations.append(0.0)

            # Rasterize line mask
            line_mask = rasterize([(l, 1) for l in lines], out_shape=(height, width), transform=transform, fill=0, dtype=np.uint8)
            line_mask = _dilate_mask(line_mask, iterations=dilation_iters)
            bands[7] = line_mask.astype(np.float32)

            # Burn line attributes
            def burn_line_attr(attr_list, band_idx):
                band = np.full((height, width), nodata_value, dtype=np.float32)
                for i, geom in enumerate(lines):
                    mask_i = rasterize([(geom, 1)], out_shape=(height, width), transform=transform, fill=0, dtype=np.uint8)
                    if dilation_iters > 0:
                        mask_i = _dilate_mask(mask_i, iterations=dilation_iters)
                    band = _safe_assign_band(band, mask_i, attr_list[i])
                bands[band_idx] = band

            burn_line_attr(line_lengths, 4)
            burn_line_attr(orientations, 5)
        else:
            if debug: print("[DEBUG] No lines found")
    else:
        if debug: print("[DEBUG] No line file provided or not found")

    # --- WATERSHED ---
    if watershed_file is not None and os.path.exists(watershed_file):
        try:
            with open(watershed_file, 'r') as f:
                wat_gj = json.load(f)
            wat_feats = wat_gj.get('features', [])
            if debug:
                print(f"[DEBUG] {len(wat_feats)} watershed polygons loaded")
        except Exception as e:
            print(f"[ERROR] reading watershed file {watershed_file}: {e}")
            wat_feats = []

        if wat_feats:
            wat_polys, wat_areas, wat_heights = [], [], []
            for feat in wat_feats:
                geom = shape(feat['geometry'])
                wat_polys.append(geom)
                wat_areas.append(float(geom.area))
                h = feat.get('properties', {}).get('height', 0.0)
                wat_heights.append(float(h))

            wat_mask = rasterize([(p, 1) for p in wat_polys], out_shape=(height, width), transform=transform, fill=0, dtype=np.uint8)
            wat_mask = _dilate_mask(wat_mask, iterations=dilation_iters)
            bands[10] = wat_mask.astype(np.float32)

            # burn watershed attributes
            wat_area_band = np.full((height, width), nodata_value, dtype=np.float32)
            wat_height_band = np.full((height, width), nodata_value, dtype=np.float32)

            for i, geom in enumerate(wat_polys):
                mask_i = rasterize([(geom, 1)], out_shape=(height, width), transform=transform, fill=0, dtype=np.uint8)
                if dilation_iters > 0:
                    mask_i = _dilate_mask(mask_i, iterations=dilation_iters)
                wat_area_band = _safe_assign_band(wat_area_band, mask_i, wat_areas[i])
                wat_height_band = _safe_assign_band(wat_height_band, mask_i, wat_heights[i])

            # scale height to 0..1
            valid_vals = wat_height_band[wat_height_band > 0]
            if valid_vals.size > 0:
                vmin = float(valid_vals.min())
                vmax = float(valid_vals.max())
                if vmax > vmin:
                    wat_height_scaled = (wat_height_band - vmin) / (vmax - vmin)
                else:
                    wat_height_scaled = np.where(wat_height_band > 0, 0.5, 0.0)
                wat_height_band = wat_height_scaled

            bands[8] = wat_area_band
            bands[9] = wat_height_band
        else:
            if debug: print("[DEBUG] No watershed polygons found")
    else:
        if debug: print("[DEBUG] No watershed file provided or not found")

    # --- Write output ---
    os.makedirs(output_folder, exist_ok=True)
    out_file = os.path.join(output_folder, f"{tile_id}_vector_metrics.tif")

    if debug: print(f"[INFO] Writing output to {out_file}")
    with rasterio.open(out_file, 'w', driver='GTiff',
                       height=height, width=width, count=11,
                       dtype=bands.dtype, crs=crs, transform=transform,
                       nodata=nodata_value) as dst:
        dst.write(bands)
        # optional: add band descriptions
        band_descriptions = [
            "polygon_area_m2",
            "polygon_point_count",
            "polygon_length_m",
            "polygon_width_bb_m",
            "line_length_m",
            "line_orientation_deg",
            "mask_polygon",
            "mask_line",
            "watershed_area_m2",
            "watershed_height_scaled",
            "mask_watershed"
        ]
        for i, desc in enumerate(band_descriptions):
            dst.set_band_description(i + 1, desc)

    if debug: print(f"[INFO] Finished tile {tile_id} -> {out_file}")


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

