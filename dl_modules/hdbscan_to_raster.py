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

def _extract_tile_id(fname: str) -> str:
    """Extract tile id like '1km_535_5938' from filename, fallback to first two underscore parts."""
    b = os.path.splitext(os.path.basename(fname))[0]
    m = re.match(r'^(1km_\d+_\d+)', b)
    if m:
        return m.group(1)
    parts = b.split('_')
    if len(parts) >= 3:
        return '_'.join(parts[:3])
    return parts[0]

def _load_geojson_features(path: str):
    """Return list of (shapely_geom, properties) for a geojson file."""
    with open(path, 'r') as f:
        gj = json.load(f)
    feats = []
    for feat in gj.get('features', []):
        geom = shape(feat['geometry'])
        props = feat.get('properties', {})
        feats.append((geom, props))
    return feats

def rasterize_geojson_pairs(line_folder: str,
                            poly_folder: str,
                            template_folder: str,
                            out_folder: str,
                            res: float = 0.2,
                            nx: int = 5000,
                            ny: int = 5000,
                            background_value: float = 0.0,
                            verbose: bool = True):
    """
    Rasterize pairs of geojsons (lines + polygons) into a 8-band GeoTIFF per tile.

    Parameters
    ----------
    line_folder : path containing line GeoJSONs (files include tile id)
    poly_folder : path containing polygon GeoJSONs (files include tile id)
    template_folder : path containing template rasters to extract origin & CRS (matching id)
    out_folder : where to write resulting GeoTIFFs
    res : pixel size in meters (default 0.2)
    nx, ny : output raster width/height in pixels (defaults 5000)
    background_value : value to fill outside polygons/lines (0)
    """

    os.makedirs(out_folder, exist_ok=True)

    # Build maps of id -> path
    line_files = glob.glob(os.path.join(line_folder, "*.geojson"))
    poly_files = glob.glob(os.path.join(poly_folder, "*.geojson"))
    template_files = glob.glob(os.path.join(template_folder, "*.tif")) + glob.glob(os.path.join(template_folder, "*.tiff"))

    line_map = { _extract_tile_id(p): p for p in line_files }
    poly_map = { _extract_tile_id(p): p for p in poly_files }
    template_map = { _extract_tile_id(p): p for p in template_files }

    # Intersection of ids that have both line and poly (and a template)
    ids = sorted(set(line_map.keys()) & set(poly_map.keys()))
    if verbose:
        print(f"Found {len(ids)} tile ids with both line+poly geojsons.")

    for tid in ids:
        try:
            line_path = line_map[tid]
            poly_path = poly_map[tid]
            # find template (must exist or error)
            tpl_path = template_map.get(tid, None)
            if tpl_path is None:
                raise FileNotFoundError(f"No template raster for tile id {tid} in template_folder")

            # load template raster transform & crs & bounds
            with rasterio.open(tpl_path) as src:
                tpl_crs = src.crs
                tpl_bounds = src.bounds  # left,bottom,right,top
                # We'll use the left (minx) and top (maxy) as origin for our new grid
                left, bottom, right, top = tpl_bounds.left, tpl_bounds.bottom, tpl_bounds.right, tpl_bounds.top

            # Build transform for requested resolution & fixed grid size (nx, ny)
            transform = from_origin(left, top, res, res)
            width, height = nx, ny

            # Read features
            poly_feats = _load_geojson_features(poly_path)
            line_feats = _load_geojson_features(line_path)

            # Prepare shapes for rasterize per-band
            # POLYGONS: gather lists of (geom, value)
            poly_mask_shapes = []
            poly_size_shapes = []       # point_count or area
            poly_width_shapes = []
            poly_height_shapes = []
            poly_points_shapes = []     # point_count attribute if present

            # We'll also keep track of polygon_id mapping for debugging
            for geom, props in poly_feats:
                # polygon mask -> 1
                poly_mask_shapes.append((mapping(geom), 1))
                # polygon point_count if available or fallback to area
                point_count = props.get('point_count', None) or props.get('pointcount', None)
                if point_count is None:
                    # fallback to polygon area (m^2)
                    point_count_val = float(geom.area)
                else:
                    point_count_val = float(point_count)
                poly_size_shapes.append((mapping(geom), point_count_val))
                # width/height from bounding box
                minx, miny, maxx, maxy = geom.bounds
                width_m = float(maxx - minx)
                height_m = float(maxy - miny)
                poly_width_shapes.append((mapping(geom), width_m))
                poly_height_shapes.append((mapping(geom), height_m))
                poly_points_shapes.append((mapping(geom), point_count_val))

            # LINES: shapes for mask (1), line length, orientation
            line_mask_shapes = []
            line_length_shapes = []
            line_orientation_shapes = []
            for geom, props in line_feats:
                # make sure geom is LineString or MultiLineString
                # mask
                line_mask_shapes.append((mapping(geom), 1))
                # length (assumes CRS units in meters)
                length_m = float(geom.length)
                line_length_shapes.append((mapping(geom), length_m))
                # orientation: compute dominant orientation angle (radians)
                # For simplicity we compute angle of linear regression over coordinates
                try:
                    coords = np.array(geom.coords)
                    if coords.shape[0] >= 2:
                        xs = coords[:,0]
                        ys = coords[:,1]
                        # linear fit slope
                        A = np.vstack([xs, np.ones_like(xs)]).T
                        m, c = np.linalg.lstsq(A, ys, rcond=None)[0]
                        angle = float(np.arctan2(m, 1.0))  # slope -> angle
                    else:
                        angle = 0.0
                except Exception:
                    angle = 0.0
                line_orientation_shapes.append((mapping(geom), angle))

            # Rasterize each prepared shapes list into numpy arrays
            out_dtype = np.float32
            poly_mask = rasterize(poly_mask_shapes, out_shape=(height, width), transform=transform,
                                  fill=background_value, dtype=np.uint8)
            poly_size = rasterize(poly_size_shapes, out_shape=(height, width), transform=transform,
                                  fill=background_value, dtype=out_dtype)
            poly_width = rasterize(poly_width_shapes, out_shape=(height, width), transform=transform,
                                  fill=background_value, dtype=out_dtype)
            poly_height = rasterize(poly_height_shapes, out_shape=(height, width), transform=transform,
                                  fill=background_value, dtype=out_dtype)
            poly_points = rasterize(poly_points_shapes, out_shape=(height, width), transform=transform,
                                  fill=background_value, dtype=out_dtype)

            line_mask = rasterize(line_mask_shapes, out_shape=(height, width), transform=transform,
                                  fill=background_value, dtype=np.uint8)
            line_length = rasterize(line_length_shapes, out_shape=(height, width), transform=transform,
                                  fill=background_value, dtype=out_dtype)
            line_orient = rasterize(line_orientation_shapes, out_shape=(height, width), transform=transform,
                                  fill=background_value, dtype=out_dtype)

            # Compose stack in requested band order (1..8)
            stack = np.vstack([
                poly_size[np.newaxis, ...].astype(np.float32),    # band1 polygon_size
                poly_width[np.newaxis, ...].astype(np.float32),   # band2 polygon_width
                poly_height[np.newaxis, ...].astype(np.float32),  # band3 polygon_height
                line_length[np.newaxis, ...].astype(np.float32),  # band4 line_length
                line_orient[np.newaxis, ...].astype(np.float32),  # band5 line_orientation
                poly_points[np.newaxis, ...].astype(np.float32),  # band6 num_points
                poly_mask[np.newaxis, ...].astype(np.uint8),      # band7 mask_polygon
                line_mask[np.newaxis, ...].astype(np.uint8)       # band8 mask_line
            ])

            # Save output GeoTIFF
            out_name = f"{tid}_vector_features.tif"
            out_path = os.path.join(out_folder, out_name)
            names = [
                "polygon_size",
                "polygon_width",
                "polygon_height",
                "line_length",
                "line_orientation",
                "num_points",
                "mask_polygon",
                "mask_line"
            ]

            # Write
            with rasterio.open(
                out_path, 'w',
                driver='GTiff',
                height=height,
                width=width,
                count=stack.shape[0],
                dtype=stack.dtype,
                crs=tpl_crs,
                transform=transform
            ) as dst:
                dst.write(stack)
                for i, n in enumerate(names, start=1):
                    dst.update_tags(i, description=n)

            if verbose:
                print(f"Wrote {out_path}")

        except Exception as e:
            print(f"Error processing tile {tid}: {e}")

    if verbose:
        print("Done.")

def create_metrics(tile_id, poly_file, line_map, mask_folder, output_folder):
    print(f"[INFO] Processing tile {tile_id}")

    if tile_id not in line_map:
        print(f"[WARN] No matching line file for {tile_id}, skipping")
        return
    line_file = line_map[tile_id]

    # Load mask for extent & transform
    mask_path = os.path.join(mask_folder, f"1km_{tile_id}_norm_mask.tif")
    if not os.path.exists(mask_path):
        print(f"[WARN] Mask not found for {tile_id}, skipping")
        return
    with rasterio.open(mask_path) as src:
        transform = src.transform
        crs = src.crs
        height, width = src.height, src.width

    bands = np.zeros((8, height, width), dtype=np.float32)

    # --- POLYGON METRICS ---
    print(f"[DEBUG] Loading polygons for {tile_id}")
    with open(poly_file) as f:
        poly_geojson = json.load(f)

    polygons = [shape(feat["geometry"]) for feat in poly_geojson["features"]]
    areas = np.array([p.area for p in polygons], dtype=np.float32)
    point_counts = np.array([feat["properties"]["point_count"] for feat in poly_geojson["features"]], dtype=np.float32)
    bbox_sizes = np.array([p.bounds for p in polygons], dtype=np.float32)  # minx, miny, maxx, maxy
    widths = bbox_sizes[:, 2] - bbox_sizes[:, 0]
    heights = bbox_sizes[:, 3] - bbox_sizes[:, 1]

    print(f"[DEBUG] Rasterizing polygon mask and metrics")
    # Rasterize polygons with multiple values at once
    poly_shapes = [(polygons[i], (areas[i], point_counts[i], widths[i], heights[i])) for i in range(len(polygons))]

    def burn_polygon_values(shapes, out_shape, transform):
        # Create separate bands for each metric
        area_band = np.zeros(out_shape, dtype=np.float32)
        point_band = np.zeros(out_shape, dtype=np.float32)
        width_band = np.zeros(out_shape, dtype=np.float32)
        height_band = np.zeros(out_shape, dtype=np.float32)

        for geom, (area, pt, w, h) in shapes:
            mask = rasterize([(geom, 1)], out_shape=out_shape, transform=transform, fill=0, dtype=np.float32)
            area_band += mask * area
            point_band += mask * pt
            width_band += mask * w
            height_band += mask * h
        return area_band, point_band, width_band, height_band

    bands[0], bands[1], bands[2], bands[3] = burn_polygon_values(poly_shapes, (height, width), transform)
    # Polygon presence mask
    bands[6] = rasterize([(p, 1) for p in polygons], out_shape=(height, width), transform=transform, fill=0, dtype=np.float32)

    # --- LINE METRICS ---
    print(f"[DEBUG] Loading lines for {tile_id}")
    with open(line_file) as f:
        line_geojson = json.load(f)

    lines = [shape(feat["geometry"]) for feat in line_geojson["features"]]
    line_lengths = np.array([l.length for l in lines], dtype=np.float32)
    orientations = np.array([degrees(atan2(l.coords[-1][1]-l.coords[0][1], l.coords[-1][0]-l.coords[0][0])) for l in lines], dtype=np.float32)

    print(f"[DEBUG] Rasterizing line mask and metrics")
    # Rasterize line values
    line_shapes = [(lines[i], (line_lengths[i], orientations[i])) for i in range(len(lines))]

    def burn_line_values(shapes, out_shape, transform):
        length_band = np.zeros(out_shape, dtype=np.float32)
        orient_band = np.zeros(out_shape, dtype=np.float32)
        for geom, (length, angle) in shapes:
            mask = rasterize([(geom, 1)], out_shape=out_shape, transform=transform, fill=0, dtype=np.float32)
            length_band += mask * length
            orient_band += mask * angle
        return length_band, orient_band

    bands[4], bands[5] = burn_line_values(line_shapes, (height, width), transform)
    bands[7] = rasterize([(l, 1) for l in lines], out_shape=(height, width), transform=transform, fill=0, dtype=np.float32)

    # --- Save ---
    out_file = os.path.join(output_folder, f"{tile_id}_vector_metrics.tif")
    os.makedirs(output_folder, exist_ok=True)
    with rasterio.open(
        out_file, 'w',
        driver='GTiff',
        height=height,
        width=width,
        count=8,
        dtype=np.float32,
        crs=crs,
        transform=transform
    ) as dst:
        for i in range(8):
            dst.write(bands[i], i + 1)
    print(f"[INFO] Rasterized metrics saved: {out_file}")


def rasterize_vector_metrics(polygon_folder: str,
                             line_folder: str,
                             mask_folder: str,
                             output_folder: str):
    """
    Rasterizes polygon and line GeoJSONs into a multi-band GeoTIFF with metrics.

    Bands:
    0 - Polygon area (m²)
    1 - Polygon point count
    2 - Polygon bounding box width
    3 - Polygon bounding box height
    4 - Line length
    5 - Line orientation (deg)
    6 - Polygon mask (1 inside polygon)
    7 - Line mask (1 inside line)
    """

    os.makedirs(output_folder, exist_ok=True)

    # Collect all polygon and line files
    polygon_files = glob.glob(os.path.join(polygon_folder, "*.geojson"))
    line_files = glob.glob(os.path.join(line_folder, "*.geojson"))

    # Index files by ID (assumes <id>_... in filename)
    def extract_id(fname):
        base = os.path.basename(fname)
        return base.split("_")[1] + "_" + base.split("_")[2]

    polygon_map = {extract_id(f): f for f in polygon_files}
    line_map = {extract_id(f): f for f in line_files}

    #for tile_id, poly_file in polygon_map.items():
   #     create_metrics(tile_id, poly_file, line_map, mask_folder, output_folder)

    Parallel(n_jobs=16)(
        delayed(create_metrics)(
            tile_id, poly_file, line_map, mask_folder, output_folder
        )
        for tile_id, poly_file in polygon_map.items()
    )

