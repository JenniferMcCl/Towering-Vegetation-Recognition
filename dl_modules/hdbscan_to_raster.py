# fixed_vector_metrics.py
"""
Rasterize polygon/line/watershed GeoJSONs into a multi-band GeoTIFF
with a strict band ordering and robust nodata handling.
"""

import os
import glob
from typing import Optional, Tuple, List
import numpy as np
import rasterio
from rasterio.features import rasterize
from shapely.geometry import shape, mapping, Polygon, MultiPolygon, LineString, MultiLineString
import json
from math import atan2, degrees
from scipy.ndimage import binary_dilation

# ---------- CONFIG ----------
DILATION_ITERS_DEFAULT = 1
WATERSHED_SCALE_MIN = 0.0  # scaled min (you can change)
WATERSHED_SCALE_MAX = 1.0  # scaled max (you can change)
CUSTOM_NODATA = -32768


# ----------------------------


def extract_id_from_fname(fname: str) -> str:
    """Extract id token like '541_5928' from filenames that are '1km_541_5928_*'"""
    base = os.path.splitext(os.path.basename(fname))[0]
    parts = base.split("_")
    # fallback if naming differs
    if len(parts) >= 3 and parts[0].startswith("1km"):
        return parts[1] + "_" + parts[2]
    # try first three parts as fallback (if fewer parts this will be trimmed)
    return "_".join(parts[:3])


def _safe_assign_band(band: np.ndarray, mask: np.ndarray, value: float, nodata_value: float):
    """
    Assign 'value' to band where mask==1 and band is still nodata.
    nodata_value can be np.nan or a numeric sentinel.
    """
    if np.isnan(nodata_value):
        unassigned = np.isnan(band)
    else:
        unassigned = band == nodata_value
    assign_loc = (mask == 1) & unassigned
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


def polygon_oriented_dims(geom: Polygon) -> Tuple[float, float]:
    """
    Compute oriented width and height via the polygon's minimum-rotated-rectangle.
    Returns (width, height) (both positive floats).
    Works for Polygon and MultiPolygon (uses largest polygon part).
    """
    if geom is None:
        return 0.0, 0.0

    # if MultiPolygon, choose the largest part
    if geom.geom_type == "MultiPolygon":
        parts = list(geom.geoms)
        geom = max(parts, key=lambda g: g.area) if parts else None
        if geom is None:
            return 0.0, 0.0

    if not isinstance(geom, Polygon):
        return 0.0, 0.0

    try:
        mrr = geom.minimum_rotated_rectangle
        coords = list(mrr.exterior.coords)
        # rectangle has 5 coordinates (closed), compute distinct edge lengths
        edge_lengths = []
        for i in range(4):
            x0, y0 = coords[i]
            x1, y1 = coords[i + 1]
            edge_lengths.append(((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5)
        # width = smaller, height = larger (or vice versa)  return (width, height) as (min,max)
        if len(edge_lengths) >= 2:
            a, b = edge_lengths[0], edge_lengths[1]
            w = float(min(a, b))
            h = float(max(a, b))
            return w, h
    except Exception:
        pass

    # Fallback to axis-aligned bbox
    minx, miny, maxx, maxy = geom.bounds
    return float(maxx - minx), float(maxy - miny)


def _collect_geoms_and_attrs(feats, geom_types=('Polygon', 'MultiPolygon')):
    """
    Collect shapely geometries and optional properties safely.
    Returns list of geometries.
    """
    geoms = []
    for feat in feats:
        try:
            geom = shape(feat.get('geometry'))
            if geom is None:
                continue
            # Accept polygons and multipolygons or lines depending on use
            if geom.geom_type in geom_types or geom_types is None:
                geoms.append((geom, feat.get('properties', {})))
        except Exception:
            continue
    return geoms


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
    Band order (1-based):
      1: polygon_area_m2
      2: polygon_point_count
      3: polygon_length_m
      4: polygon_width_bb_m (oriented width)
      5: line_length_m
      6: line_orientation_deg
      7: mask_polygon (0/1)
      8: mask_line (0/1)
      9: watershed_area_m2
      10: watershed_height_scaled (0..1, per tile)
      11: mask_watershed (0/1)

    nodata_value: a numeric sentinel or np.nan to indicate "no coverage".
    """

    if debug:
        print(f"[INFO] Start processing tile {tile_id}")

    # template mask expected to provide transform/crs/shape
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

    # Prepare bands initialized to nodata
    bands = np.full((11, height, width), nodata_value, dtype=np.float32)

    # -------------------
    # POLYGONS
    # -------------------
    polygons = []
    poly_props = []
    try:
        with open(poly_file, 'r') as f:
            poly_gj = json.load(f)
        poly_feats = poly_gj.get('features', [])
        if debug:
            print(f"[DEBUG] {len(poly_feats)} polygon features in {poly_file}")
    except Exception as e:
        print(f"[ERROR] reading polygon file {poly_file}: {e}")
        poly_feats = []

    if poly_feats:
        # collect geometry and properties
        for feat in poly_feats:
            try:
                geom = shape(feat.get('geometry'))
                if geom is None:
                    continue
                # accept Polygon and MultiPolygon
                if geom.geom_type not in ("Polygon", "MultiPolygon"):
                    continue
                polygons.append(geom)
                poly_props.append(feat.get('properties', {}))
            except Exception:
                continue

        if len(polygons) > 0:
            # polygon mask
            try:
                poly_mask = rasterize([(p, 1) for p in polygons],
                                      out_shape=(height, width),
                                      transform=transform,
                                      fill=0,
                                      dtype=np.uint8)
                poly_mask = _dilate_mask(poly_mask, iterations=dilation_iters)
                bands[6] = poly_mask.astype(np.float32)
            except Exception as e:
                if debug:
                    print(f"[WARN] Failed to rasterize polygon mask: {e}")

            # Prepare attribute lists matched to polygons
            areas = []
            point_counts = []
            widths = []
            heights = []
            lengths = []

            for geom, props in zip(polygons, poly_props):
                try:
                    areas.append(float(geom.area))
                except Exception:
                    areas.append(0.0)
                # point_count property optional
                pc = props.get('point_count', props.get('pointCount', 0))
                try:
                    point_counts.append(float(pc))
                except Exception:
                    point_counts.append(0.0)
                # oriented dims + length estimate (max of oriented dims)
                w, h = polygon_oriented_dims(geom)
                widths.append(float(w))
                heights.append(float(h))
                lengths.append(float(max(w, h)))

            # burn attributes safely into bands (use nodata-aware assign)
            def burn_polygon_attr(attr_list, band_idx):
                band = np.full((height, width), nodata_value, dtype=np.float32)
                for geom, val in zip(polygons, attr_list):
                    parts = [geom]
                    if geom.geom_type == "MultiPolygon":
                        parts = list(geom.geoms)
                    for part in parts:
                        mask_i = rasterize([(part, 1)], out_shape=(height, width), transform=transform, fill=0,
                                           dtype=np.uint8)
                        if dilation_iters > 0:
                            mask_i = _dilate_mask(mask_i, iterations=dilation_iters)
                        band = _safe_assign_band(band, mask_i, val, nodata_value)
                bands[band_idx] = band

            burn_polygon_attr(areas, 0)  # polygon_area_m2
            burn_polygon_attr(point_counts, 1)  # polygon_point_count
            burn_polygon_attr(lengths, 2)  # polygon_length_m
            burn_polygon_attr(widths, 3)  # polygon_width_bb_m (oriented)
        else:
            if debug:
                print("[DEBUG] No valid polygon geometries after parsing.")
    else:
        if debug:
            print("[DEBUG] No polygon features in file")

    # -------------------
    # LINES
    # -------------------
    if line_file is not None and os.path.exists(line_file):
        lines = []
        line_props = []
        try:
            with open(line_file, 'r') as f:
                line_gj = json.load(f)
            line_feats = line_gj.get('features', [])
            if debug:
                print(f"[DEBUG] {len(line_feats)} line features in {line_file}")
        except Exception as e:
            print(f"[ERROR] reading line file {line_file}: {e}")
            line_feats = []

        for feat in line_feats:
            try:
                geom = shape(feat.get('geometry'))
                if geom is None:
                    continue
                if geom.geom_type not in ("LineString", "MultiLineString"):
                    continue
                lines.append(geom)
                line_props.append(feat.get('properties', {}))
            except Exception:
                continue

        if len(lines) > 0:
            # rasterize line mask
            try:
                line_mask = rasterize([(l, 1) for l in lines],
                                      out_shape=(height, width),
                                      transform=transform,
                                      fill=0,
                                      dtype=np.uint8)
                line_mask = _dilate_mask(line_mask, iterations=dilation_iters)
                bands[7] = line_mask.astype(np.float32)
            except Exception as e:
                if debug:
                    print(f"[WARN] Failed to rasterize line mask: {e}")

            # compute attributes
            line_lengths = []
            orientations = []
            for geom, props in zip(lines, line_props):
                # length (Shapely length)
                try:
                    line_lengths.append(float(geom.length))
                except Exception:
                    line_lengths.append(0.0)
                # orientation: try to get an angle, handle MultiLineString
                angle_deg = 0.0
                try:
                    if geom.geom_type == "LineString":
                        coords = list(geom.coords)
                        dx = coords[-1][0] - coords[0][0]
                        dy = coords[-1][1] - coords[0][1]
                        angle_deg = float(degrees(atan2(dy, dx)))
                    elif geom.geom_type == "MultiLineString":
                        # take the longest part's endpoints
                        parts = list(geom.geoms)
                        longest = max(parts, key=lambda p: p.length) if parts else None
                        if longest is not None:
                            coords = list(longest.coords)
                            dx = coords[-1][0] - coords[0][0]
                            dy = coords[-1][1] - coords[0][1]
                            angle_deg = float(degrees(atan2(dy, dx)))
                except Exception:
                    angle_deg = 0.0
                orientations.append(angle_deg)

            # burn into bands
            def burn_line_attr(attr_list, band_idx):
                band = np.full((height, width), nodata_value, dtype=np.float32)
                for geom, val in zip(lines, attr_list):
                    parts = [geom]
                    if geom.geom_type == "MultiLineString":
                        parts = list(geom.geoms)
                    for part in parts:
                        mask_i = rasterize([(part, 1)], out_shape=(height, width), transform=transform, fill=0,
                                           dtype=np.uint8)
                        if dilation_iters > 0:
                            mask_i = _dilate_mask(mask_i, iterations=dilation_iters)
                        band = _safe_assign_band(band, mask_i, val, nodata_value)
                bands[band_idx] = band

            burn_line_attr(line_lengths, 4)  # line_length_m
            burn_line_attr(orientations, 5)  # line_orientation_deg
        else:
            if debug:
                print("[DEBUG] No valid line geometries after parsing.")
    else:
        if debug:
            print("[DEBUG] No line file provided or not found")

    # -------------------
    # WATERSHED
    # -------------------
    if watershed_file is not None and os.path.exists(watershed_file):
        wat_polys = []
        wat_props = []
        try:
            with open(watershed_file, 'r') as f:
                wat_gj = json.load(f)
            wat_feats = wat_gj.get('features', [])
            if debug:
                print(f"[DEBUG] {len(wat_feats)} watershed features in {watershed_file}")
        except Exception as e:
            print(f"[ERROR] reading watershed file {watershed_file}: {e}")
            wat_feats = []

        for feat in wat_feats:
            try:
                geom = shape(feat.get('geometry'))
                if geom is None:
                    continue
                if geom.geom_type not in ("Polygon", "MultiPolygon"):
                    continue
                wat_polys.append(geom)
                wat_props.append(feat.get('properties', {}))
            except Exception:
                continue

        if len(wat_polys) > 0:
            try:
                # Rasterize a single id map: each polygon gets a unique integer id (1..N)
                shapes_for_raster = []
                for idx, geom in enumerate(wat_polys):
                    # use idx+1 as the burn value so 0 is background
                    shapes_for_raster.append((geom, idx + 1))
                id_map = rasterize(shapes_for_raster,
                                   out_shape=(height, width),
                                   transform=transform,
                                   fill=0,
                                   dtype=np.int32)

                # binary mask of any watershed presence
                wat_mask = (id_map > 0).astype(np.uint8)
                # dilate overall presence mask (keeps quick check)
                if dilation_iters > 0:
                    wat_mask = _dilate_mask(wat_mask, iterations=dilation_iters)
                bands[10] = wat_mask.astype(np.float32)
            except Exception as e:
                if debug:
                    print(f"[WARN] Failed to rasterize watershed id_map: {e}")
                # fallback: set empty arrays and skip detailed assignment
                wat_mask = np.zeros((height, width), dtype=np.uint8)
                id_map = np.zeros((height, width), dtype=np.int32)

            # Prepare output bands initialized to nodata
            wat_area_band = np.full((height, width), nodata_value, dtype=np.float32)
            wat_height_band = np.full((height, width), nodata_value, dtype=np.float32)

            # Collect heights and areas per polygon (ordered to match id_map indices)
            n_polys = len(wat_polys)
            areas_arr = np.zeros(n_polys, dtype=np.float32)
            heights_arr = np.zeros(n_polys, dtype=np.float32)

            for i, (geom, props) in enumerate(zip(wat_polys, wat_props)):
                try:
                    areas_arr[i] = float(geom.area)
                except Exception:
                    areas_arr[i] = 0.0
                h = props.get('height', props.get('elevation', 0.0))
                try:
                    heights_arr[i] = float(h)
                except Exception:
                    heights_arr[i] = 0.0

            # Determine empty-mask predicate for nodata detection
            if np.isnan(nodata_value):
                def is_empty_band(b):
                    return np.isnan(b)
            else:
                def is_empty_band(b):
                    return (b == nodata_value)

            # For performance: get list of unique ids present (exclude 0)
            unique_ids = np.unique(id_map)
            unique_ids = unique_ids[unique_ids > 0]

            # For each id, create boolean mask and assign values where target band is still nodata
            # This preserves "first-wins" if you run ids in the original order (1..N)
            if unique_ids.size > 0:
                if debug:
                    print(f"[DEBUG] Assigning attributes for {unique_ids.size} watershed polygons (vectorized)")

                # iterate in increasing id order => keeps first-wins for overlapping pixels
                for uid in np.sort(unique_ids):
                    idx = int(uid - 1)  # zero-based index into areas_arr/heights_arr
                    # create boolean mask for this id
                    mask_i = (id_map == uid).astype(np.uint8)
                    if dilation_iters > 0:
                        mask_i = _dilate_mask(mask_i, iterations=dilation_iters)

                    # compute where to write = mask_i == 1 AND target is empty (nodata)
                    write_loc_area = mask_i.astype(bool) & is_empty_band(wat_area_band)
                    write_loc_height = mask_i.astype(bool) & is_empty_band(wat_height_band)

                    if np.any(write_loc_area):
                        wat_area_band[write_loc_area] = areas_arr[idx]
                    if np.any(write_loc_height):
                        wat_height_band[write_loc_height] = heights_arr[idx]

            # Scale heights to 0..1 per tile if requested (only on valid pixels)
            if scale_watershed:
                # valid pixels are those not equal to nodata
                if np.isnan(nodata_value):
                    valid_mask = ~np.isnan(wat_height_band)
                else:
                    valid_mask = (wat_height_band != nodata_value)

                valid_values = wat_height_band[valid_mask]
                if valid_values.size > 0:
                    vmin = float(valid_values.min())
                    vmax = float(valid_values.max())
                    if vmax > vmin:
                        scaled = np.full_like(wat_height_band, nodata_value, dtype=np.float32)
                        # scale only valid positions
                        scaled_vals = (valid_values - vmin) / (vmax - vmin)
                        scaled[valid_mask] = scaled_vals
                        wat_height_band = scaled
                    else:
                        # all equal values -> set mid-value 0.5 on valid pixels
                        if np.isnan(nodata_value):
                            wat_height_band[valid_mask] = 0.5
                        else:
                            tmp = np.full_like(wat_height_band, nodata_value, dtype=np.float32)
                            tmp[valid_mask] = 0.5
                            wat_height_band = tmp
                # else leave as nodata

            # Store in final bands
            bands[8] = wat_area_band
            bands[9] = wat_height_band

        else:
            if debug:
                print("[DEBUG] No valid watershed polygons after parsing")
    else:
        if debug:
            print("[DEBUG] No watershed file provided or not found")

    # -------------------
    # Finalize and write
    # -------------------
    os.makedirs(output_folder, exist_ok=True)
    out_file = os.path.join(output_folder, f"{tile_id}_vector_metrics.tif")

    # Before writing: ensure we replace any internal np.nan with the nodata numeric if nodata_value is finite
    write_bands = bands.copy()
    if not np.isnan(nodata_value):
        # replace np.nan with nodata_value
        write_bands = np.where(np.isnan(write_bands), nodata_value, write_bands)

    # write GeoTIFF
    if debug:
        print(f"[INFO] Writing output to {out_file}")

    with rasterio.open(out_file, 'w', driver='GTiff',
                       height=height, width=width, count=write_bands.shape[0],
                       dtype=write_bands.dtype, crs=crs, transform=transform,
                       nodata=(nodata_value if not np.isnan(nodata_value) else None)) as dst:
        dst.write(write_bands)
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
            try:
                dst.set_band_description(i + 1, desc)
            except Exception:
                # ignore if driver does not support
                pass

    if debug:
        print(f"[INFO] Finished tile {tile_id} -> {out_file}")
    return out_file


def rasterize_vector_metrics(polygon_folder: str,
                             line_folder: str,
                             watershed_folder: str,
                             mask_folder: str,
                             output_folder: str,
                             n_jobs: int = -1,
                             dilation_iters: int = DILATION_ITERS_DEFAULT,
                             scale_watershed: bool = True,
                             nodata_value: float = CUSTOM_NODATA):
    """
    Parallel driver over the folder contents. Matches files by tile id and dispatches create_metrics.
    """

    poly_files = glob.glob(os.path.join(polygon_folder, "*.geojson"))
    line_files = glob.glob(os.path.join(line_folder, "*.geojson"))
    wat_files = glob.glob(os.path.join(watershed_folder, "*.geojson"))

    poly_map = {extract_id_from_fname(p): p for p in poly_files}
    line_map = {extract_id_from_fname(l): l for l in line_files}
    wat_map = {extract_id_from_fname(w): w for w in wat_files}

    tile_ids = sorted(poly_map.keys())
    if len(tile_ids) == 0:
        print("[WARN] No polygon files found in polygon_folder")
        return

    tasks = []
    for tid in tile_ids:
        poly_file = poly_map[tid]
        line_file = line_map.get(tid, None)
        wat_file = wat_map.get(tid, None)
        tasks.append((tid, poly_file, line_file, wat_file))

    # simple sequential or joblib parallel
    if n_jobs is None or n_jobs <= 1:
        for tid, poly_file, line_file, wat_file in tasks:
            create_metrics(tid, poly_file, line_file, wat_file, mask_folder, output_folder,
                           dilation_iters=dilation_iters, scale_watershed=scale_watershed,
                           nodata_value=nodata_value, debug=True)
    else:
        from joblib import Parallel, delayed
        Parallel(n_jobs=n_jobs)(
            delayed(create_metrics)(tid, poly_file, line_file, wat_file, mask_folder, output_folder,
                                    dilation_iters, scale_watershed, nodata_value, True)
            for tid, poly_file, line_file, wat_file in tasks
        )

    print("[INFO] All tiles processed.")
