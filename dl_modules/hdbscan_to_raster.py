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
from scipy.ndimage import binary_dilation, distance_transform_edt
from dl_modules.io_utils import normalize_stack, save_histograms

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


def fill_mask_nearest(mask: np.ndarray, values: np.ndarray, nodata_value: float) -> np.ndarray:
    """
    Fill a raster (values) at nodata positions with the nearest non-nodata pixel using distance transform.

    Parameters
    ----------
    mask : np.ndarray
        Boolean mask of valid pixels (True = valid, False = nodata)
    values : np.ndarray
        Float array with nodata_value marking missing pixels
    nodata_value : float
        The nodata value in 'values'

    Returns
    -------
    filled : np.ndarray
        Array with nodata pixels replaced by nearest valid value
    """
    # Identify valid pixels
    if np.isnan(nodata_value):
        valid_mask = ~np.isnan(values)
    else:
        valid_mask = values != nodata_value

    if np.any(valid_mask):
        # distance transform on inverted valid_mask
        distances, indices = distance_transform_edt(~valid_mask, return_indices=True)
        # map all positions to nearest valid value
        filled = values[indices[0], indices[1]]
        # keep original valid values intact
        filled[valid_mask] = values[valid_mask]
        return filled
    else:
        # nothing to fill
        return values.copy()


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

        # --- Vectorized polygon block ---
        if len(polygons) > 0:
            try:
                n = len(polygons)
                shapes_for_raster = [(polygons[i], i + 1) for i in range(n - 1, -1, -1)]
                poly_id_map = rasterize(shapes_for_raster,
                                        out_shape=(height, width),
                                        transform=transform,
                                        fill=0,
                                        dtype=np.int32)
            except Exception as e:
                if debug: print(f"[WARN] Failed to rasterize polygon id_map: {e}")
                poly_id_map = np.zeros((height, width), dtype=np.int32)

            base_mask = (poly_id_map > 0)
            if dilation_iters > 0:
                dilated_mask = _dilate_mask(base_mask.astype(np.uint8), iterations=dilation_iters).astype(bool)
            else:
                dilated_mask = base_mask

            # compute attributes arrays in original order
            areas_arr = np.zeros(n, dtype=np.float32)
            point_counts_arr = np.zeros(n, dtype=np.float32)
            widths_arr = np.zeros(n, dtype=np.float32)
            heights_arr = np.zeros(n, dtype=np.float32)
            lengths_arr = np.zeros(n, dtype=np.float32)

            for i, (geom, props) in enumerate(zip(polygons, poly_props)):
                try:
                    areas_arr[i] = float(geom.area)
                except Exception:
                    areas_arr[i] = 0.0
                pc = props.get('point_count', props.get('pointCount', 0))
                try:
                    point_counts_arr[i] = float(pc)
                except Exception:
                    point_counts_arr[i] = 0.0
                # use a helper polygon_oriented_dims(geom) if you have it else fallback to bbox dims
                try:
                    w, h = polygon_oriented_dims(geom)
                except Exception:
                    minx, miny, maxx, maxy = geom.bounds
                    w, h = maxx - minx, maxy - miny
                widths_arr[i] = float(w)
                heights_arr[i] = float(h)
                lengths_arr[i] = float(max(w, h))

            # fill id_map for dilated pixels using nearest neighbor (vectorized)
            id_map_filled = poly_id_map.copy()
            if dilation_iters > 0 and base_mask.any():
                distances, nearest_idx = distance_transform_edt(~base_mask, return_distances=True, return_indices=True)
                nearest_y, nearest_x = nearest_idx[0], nearest_idx[1]
                nearest_ids = poly_id_map[nearest_y, nearest_x]
                fill_loc = dilated_mask & (~base_mask)
                if np.any(fill_loc):
                    id_map_filled[fill_loc] = nearest_ids[fill_loc]

            # build attribute rasters
            if id_map_filled.max() > 0:
                valid = id_map_filled > 0
                idxs = id_map_filled[valid].astype(np.int64) - 1
                poly_area_band = np.full((height, width), nodata_value, dtype=np.float32)
                poly_pc_band = np.full((height, width), nodata_value, dtype=np.float32)
                poly_width_band = np.full((height, width), nodata_value, dtype=np.float32)
                poly_height_band = np.full((height, width), nodata_value, dtype=np.float32)
                poly_length_band = np.full((height, width), nodata_value, dtype=np.float32)

                poly_area_band[valid] = areas_arr[idxs]
                poly_pc_band[valid] = point_counts_arr[idxs]
                poly_width_band[valid] = widths_arr[idxs]
                poly_height_band[valid] = heights_arr[idxs]
                poly_length_band[valid] = lengths_arr[idxs]

                bands[0] = poly_area_band
                bands[1] = poly_pc_band
                # we keep band 2 as polygon_length (compat) if needed or reorder as earlier expectation
                bands[2] = poly_length_band
                bands[3] = poly_width_band
                # polygon presence mask
                bands[6] = (id_map_filled > 0).astype(np.float32)
            else:
                # no polygons -> leave as nodata
                if debug: print("[DEBUG] No polygons rendered into id_map")
                bands[0] = np.full((height, width), nodata_value, dtype=np.float32)
                bands[1] = np.full((height, width), nodata_value, dtype=np.float32)
                bands[2] = np.full((height, width), nodata_value, dtype=np.float32)
                bands[3] = np.full((height, width), nodata_value, dtype=np.float32)
                bands[6] = np.zeros((height, width), dtype=np.float32)
        else:
            if debug:
                print("[DEBUG] No polygons found - polygon bands remain nodata")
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

        # --- Vectorized line block ---
        if len(lines) > 0:
            try:
                m = len(lines)
                shapes_for_raster = [(lines[i], i + 1) for i in range(m - 1, -1, -1)]
                line_id_map = rasterize(shapes_for_raster,
                                        out_shape=(height, width),
                                        transform=transform,
                                        fill=0,
                                        dtype=np.int32)
            except Exception as e:
                if debug: print(f"[WARN] Failed to rasterize line id_map: {e}")
                line_id_map = np.zeros((height, width), dtype=np.int32)

            base_mask = (line_id_map > 0)
            if dilation_iters > 0:
                dilated_mask = _dilate_mask(base_mask.astype(np.uint8), iterations=dilation_iters).astype(bool)
            else:
                dilated_mask = base_mask

            # compute attributes arrays
            lengths_arr = np.zeros(m, dtype=np.float32)
            orients_arr = np.zeros(m, dtype=np.float32)
            for i, (geom, props) in enumerate(zip(lines, line_props)):
                try:
                    lengths_arr[i] = float(geom.length)
                except Exception:
                    lengths_arr[i] = 0.0
                # orientation: take main segment / longest part if MultiLineString
                angle_deg = 0.0
                try:
                    if geom.geom_type == "LineString":
                        coords = list(geom.coords)
                        dx = coords[-1][0] - coords[0][0]
                        dy = coords[-1][1] - coords[0][1]
                        angle_deg = float(degrees(atan2(dy, dx)))
                    elif geom.geom_type == "MultiLineString":
                        parts = list(geom.geoms)
                        if parts:
                            longest = max(parts, key=lambda p: p.length)
                            coords = list(longest.coords)
                            dx = coords[-1][0] - coords[0][0]
                            dy = coords[-1][1] - coords[0][1]
                            angle_deg = float(degrees(atan2(dy, dx)))
                except Exception:
                    angle_deg = 0.0
                orients_arr[i] = angle_deg

            # fill dilated pixels by nearest line id (vectorized)
            id_map_filled = line_id_map.copy()
            if dilation_iters > 0 and base_mask.any():
                distances, nearest_idx = distance_transform_edt(~base_mask, return_distances=True, return_indices=True)
                nearest_y, nearest_x = nearest_idx[0], nearest_idx[1]
                nearest_ids = line_id_map[nearest_y, nearest_x]
                fill_loc = dilated_mask & (~base_mask)
                if np.any(fill_loc):
                    id_map_filled[fill_loc] = nearest_ids[fill_loc]

            # build bands
            if id_map_filled.max() > 0:
                valid = id_map_filled > 0
                idxs = id_map_filled[valid].astype(np.int64) - 1
                line_length_band = np.full((height, width), nodata_value, dtype=np.float32)
                line_orient_band = np.full((height, width), nodata_value, dtype=np.float32)

                line_length_band[valid] = lengths_arr[idxs]
                line_orient_band[valid] = orients_arr[idxs]

                bands[4] = line_length_band
                bands[5] = line_orient_band
                bands[7] = (id_map_filled > 0).astype(np.float32)
            else:
                if debug: print("[DEBUG] No lines rendered")
                bands[4] = np.full((height, width), nodata_value, dtype=np.float32)
                bands[5] = np.full((height, width), nodata_value, dtype=np.float32)
                bands[7] = np.zeros((height, width), dtype=np.float32)
        else:
            if debug:
                print("[DEBUG] No lines found - line bands remain nodata")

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

        # --- Vectorized watershed block ---
        if len(wat_polys) > 0:
            try:
                n = len(wat_polys)
                # rasterize shapes in REVERSED order with original index values,
                # so the resulting id_map yields "first-wins" semantics.
                shapes_for_raster = [(wat_polys[i], i + 1) for i in range(n - 1, -1, -1)]
                id_map = rasterize(shapes_for_raster,
                                   out_shape=(height, width),
                                   transform=transform,
                                   fill=0,
                                   dtype=np.int32)
            except Exception as e:
                if debug: print(f"[WARN] Failed to rasterize watershed id_map: {e}")
                id_map = np.zeros((height, width), dtype=np.int32)

            # initial mask (where any watershed exists)
            base_mask = (id_map > 0)
            # optionally dilate the overall mask (fast)
            if dilation_iters > 0:
                dilated_mask = _dilate_mask(base_mask.astype(np.uint8), iterations=dilation_iters).astype(bool)
            else:
                dilated_mask = base_mask

            # prepare arrays of properties in original order
            areas_arr = np.zeros(n, dtype=np.float32)
            heights_arr = np.zeros(n, dtype=np.float32)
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

            # If dilation expanded the mask, fill the dilated pixels by nearest polygon id
            id_map_filled = id_map.copy()
            if dilation_iters > 0:
                # compute nearest non-zero id indices for all pixels
                # distance_transform_edt on the inverse (nonzero==True) returns nearest True indices
                if base_mask.any():
                    # get coordinates of nearest base_mask True pixel for every pixel
                    distances, nearest_idx = distance_transform_edt(~base_mask,
                                                                    return_distances=True,
                                                                    return_indices=True)
                    # nearest_idx is shape (2, H, W) with coordinates of nearest True position
                    nearest_y = nearest_idx[0]
                    nearest_x = nearest_idx[1]
                    # map id values from nearest real polygon pixel
                    nearest_ids = id_map[nearest_y, nearest_x]
                    # assign only to pixels that are in dilated_mask but were not in base_mask
                    fill_loc = dilated_mask & (~base_mask)
                    if np.any(fill_loc):
                        id_map_filled[fill_loc] = nearest_ids[fill_loc]
                else:
                    # no base polygons -> id_map_filled stays zeros
                    pass

            # final mask after filling
            wat_mask = (id_map_filled > 0).astype(np.uint8)
            bands[10] = wat_mask.astype(np.float32)

            # Build attribute rasters by vectorized indexing
            if id_map_filled.max() > 0:
                # create arrays of same shape with nodata default
                wat_area_band = np.full((height, width), nodata_value, dtype=np.float32)
                wat_height_band = np.full((height, width), nodata_value, dtype=np.float32)

                # boolean where there is a polygon id
                valid = id_map_filled > 0
                if np.any(valid):
                    # map (id-1) -> index into areas_arr/heights_arr
                    idxs = id_map_filled[valid].astype(np.int64) - 1
                    wat_area_band[valid] = areas_arr[idxs]
                    wat_height_band[valid] = heights_arr[idxs]

                wat_height_band = fill_mask_nearest(wat_mask.astype(bool), wat_height_band, nodata_value)

                # Scale heights per tile (only on valid pixels)
                if scale_watershed:
                    if np.isnan(nodata_value):
                        valid_mask = ~np.isnan(wat_height_band)
                    else:
                        valid_mask = wat_height_band != nodata_value
                    vals = wat_height_band[valid_mask]
                    if vals.size > 0:
                        vmin = float(vals.min());
                        vmax = float(vals.max())
                        if vmax > vmin:
                            scaled = np.full_like(wat_height_band, nodata_value, dtype=np.float32)
                            scaled[valid_mask] = (wat_height_band[valid_mask] - vmin) / (vmax - vmin)
                            wat_height_band = scaled
                        else:
                            # constant -> set mid value
                            if np.isnan(nodata_value):
                                wat_height_band[valid_mask] = 0.5
                            else:
                                tmp = np.full_like(wat_height_band, nodata_value, dtype=np.float32)
                                tmp[valid_mask] = 0.5
                                wat_height_band = tmp
                # store bands
                bands[8] = wat_area_band
                bands[9] = wat_height_band
            else:
                # no polygons -> keep nodata
                bands[8] = np.full((height, width), nodata_value, dtype=np.float32)
                bands[9] = np.full((height, width), nodata_value, dtype=np.float32)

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
    basename = os.path.splitext(os.path.basename(output_path))[0]
    out_file = os.path.join(output_folder, f"{basename}_vector_metrics.tif")

    # Before writing: ensure we replace any internal np.nan with the nodata numeric if nodata_value is finite
    write_bands = bands.copy()
    if not np.isnan(nodata_value):
        # replace np.nan with nodata_value
        write_bands = np.where(np.isnan(write_bands), nodata_value, write_bands)

    names = [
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

    write_bands = normalize_stack(write_bands)

    hist_folder = os.path.join(output_folder, "histograms")
    save_histograms(write_bands, names, hist_folder, basename)

    # write GeoTIFF
    if debug:
        print(f"[INFO] Writing output to {out_file}")

    with rasterio.open(out_file, 'w', driver='GTiff',
                       height=height, width=width, count=write_bands.shape[0],
                       dtype=write_bands.dtype, crs=crs, transform=transform,
                       nodata=(nodata_value if not np.isnan(nodata_value) else None)) as dst:
        dst.write(write_bands)
        band_descriptions = names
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
