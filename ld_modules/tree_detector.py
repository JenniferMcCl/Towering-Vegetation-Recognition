#--------------------------------------------------------------------------------------------------------------------------------
# Name:        tree_detector
# Purpose:
#
# Author:      jennifer.mcclelland
#
# Created:     2025
# Copyright:   (c) jennifer.mcclelland 2025
#
#--------------------------------------------------------------------------------------------------------------------------------

import os
from pathlib import Path

import laspy
import numpy as np
import geopandas as gpd

import rasterio
from shapely.geometry import Point, Polygon
from rasterio.features import shapes

from joblib import Parallel, delayed
from itertools import product

from scipy.ndimage import maximum_filter
from skimage.morphology import disk
from skimage.segmentation import watershed, relabel_sequential
from skimage.feature import peak_local_max
from skimage.morphology import remove_small_objects
from scipy.ndimage import binary_dilation, gaussian_filter

from ld_modules.geotiff_creator import GeoTiffCreator
from ld_modules.las_to_file_creator import LasToFileCreator

class TreeDetector:
    def __init__(self, resolution=0.5, downscale = True, min_tree_height=3.0,  max_tree_height=3.0,
                 use_class_filter=False, vegetation_classes={3,4,5}, rgb_nan=-32768):
        """
        Initialize tree detector.
        - resolution: target raster resolution in meters
        - min_tree_height: minimum height to consider a tree
        - use_class_filter: whether to filter by class
        - vegetation_classes: LAS class codes for vegetation (e.g., {5} for high vegetation)
        """
        self.resolution = resolution
        self.downscale = downscale
        self.min_tree_height = min_tree_height
        self.max_tree_height = max_tree_height
        self.use_class_filter = use_class_filter
        self.vegetation_classes = vegetation_classes
        self.rgb_nan = rgb_nan

    def las_to_chm_from_normalized(self, las_path, chm_raster_path, chm_plot_path, chm_veg_raster):
        """
        Generate CHM from a normalized LAS file by gridding max height per cell.
        Includes saving, plotting, and filtering by vegetation classes.

        Parameters:
            las_path: path to LAS file
            chm_raster_path: path to save DEM/CHM raster
            chm_plot_path: path to save plot
            chm_veg_raster: path to save masked CHM raster (vegetation only)
            nodata_value: value for masked pixels
            mask_dilation_iterations: optional dilation to slightly expand vegetation mask
        """

        # --- Read LAS ---
        las = laspy.read(las_path)
        x, y, z = las.x, las.y, las.z

        # --- create output folder next to input laz ---
        laz_dir, laz_name = os.path.split(las_path)
        mask_dir = os.path.join(os.path.dirname(laz_dir), "mask")
        os.makedirs(mask_dir, exist_ok=True)
        mask_path = os.path.join(mask_dir, os.path.splitext(laz_name)[0] + "_mask.tif")

        # --- Generate CHM raster ---
        _, dem_masked = LasToFileCreator.create_interp_las_save_raster_and_plot(
            x, y, z, las.x, las.y, chm_raster_path, chm_plot_path, "nearest", False, self.rgb_nan,
        )

        if not os.path.exists(mask_path):
            # --- Generate the mask and keep in memory ---
            mask_r, transform = GeoTiffCreator.las_to_class_mask_geotiff(
                las_path,
                mask_path,
                classes=list(self.vegetation_classes),  # e.g., vegetation classes
                downscale=True,
                down_scale_factor=0.2,
                fill_holes=True,
                hole_size=3
            )
        else:
            mask_r, transform = None, None
            with rasterio.open(mask_path) as src:
                mask_r = src.read(1).astype(np.uint8)
                transform = src.transform

        # --- Apply mask to CHM raster ---
        dem_masked_final = np.where(mask_r, dem_masked, self.rgb_nan)

        if not os.path.exists(chm_veg_raster):
            with rasterio.open(
                    chm_veg_raster,
                    'w',
                    driver='GTiff',
                    height=dem_masked_final.shape[0],
                    width=dem_masked_final.shape[1],
                    count=1,
                    dtype=dem_masked_final.dtype,
                    transform=transform,
                    crs='EPSG:25832',
                    nodata=self.rgb_nan
            ) as dst:
                dst.write(dem_masked_final, 1)

            print(f"Saved masked DEM with vegetation to {chm_veg_raster}")

    def load_chm(self, chm_path, nodata_value=None):
        with rasterio.open(chm_path) as src:
            chm = src.read(1).astype(np.float32)
            transform = src.transform
            nodata = src.nodata if nodata_value is None else nodata_value

        # Apply thresholds
        chm[(chm < 0) | (chm > self.max_tree_height)] = np.nan
        chm[chm < self.min_tree_height] = np.nan

        # Restore NaNs from nodata
        if nodata is not None:
            chm = np.where(chm == nodata, np.nan, chm)

        # Restore height threshold (if you want the same masking)
        if self.min_tree_height is not None:
            chm[chm < self.min_tree_height] = np.nan

        return chm, transform

    def create_tree_tops(self, path, output_geojson, watershed=True):
        """Main entry point: generate CHM, detect trees, and export GeoJSON"""

        path_r = path.replace(".las", ".tiff")
        path_p = path.replace(".las", ".png")
        path_veg = path.replace(".las", "_veg.tiff")
        ext = os.path.splitext(path)[1].lower()
        if ext in ['.las', '.laz']:
            self.las_to_chm_from_normalized(path, path_r, path_p, path_veg, nodata_value=self.rgb_nan)
        else:
            raise ValueError("Unsupported file format")

        chm, transform = self.load_chm(path_r, nodata_value=self.rgb_nan)

        gdf = None
        if watershed:
            gdf = self.detect_tree_tops_by_watershed(chm, 2, self.min_tree_height, output_geojson , transform)
        else:
            gdf = self.detect_tree_top_by_max(chm, transform, output_geojson)
        return gdf

    def detect_tree_tops_by_watershed(self, chm, min_distance=1, min_tree_height=3.0, geojson_path="", transform=None):
        """Detect local maxima as tree tops using maximum filter"""
        coordinates = peak_local_max(chm, min_distance=min_distance, threshold_abs=min_tree_height, exclude_border=False)
        markers = np.zeros_like(chm, dtype=int)
        for i, (r, c) in enumerate(coordinates, start=1):
            markers[r, c] = i

        # Watershed on -CHM to grow from peaks
        #labels = watershed(-chm, markers, mask=~np.isnan(chm))

        labels = self.parallel_chm_segmentation(chm, markers, mask=~np.isnan(chm),
                                    tile_size=512, overlap=32, n_jobs=8, mode="watershed")

        # Optional: remove very small segments
        labels = remove_small_objects(labels, min_size=2)

        polygons = []
        heights = []
        for geom, value in shapes(labels.astype(np.int32), mask=labels > 0, transform=transform):
            poly = Polygon(geom['coordinates'][0])
            if poly.is_valid and poly.area > 1:
                polygons.append(poly)
                # Estimate tree height as max CHM value in that crown
                mask = labels == value
                heights.append(np.nanmax(chm[mask]))

        gdf = gpd.GeoDataFrame({'height': heights}, geometry=polygons, crs='EPSG:25832')
        gdf.to_file(Path(geojson_path), driver='GeoJSON')
        print(f"Saved Watershed Treetops to: {geojson_path}")
        return gdf

    def detect_tree_top_by_max(self, chm, transform, output_path, footprint_radius):
        """Detect local maxima as tree tops using maximum filter and create geojsons"""
        #tree_mask = self.get_tree_tops_max(chm)
        tree_mask = self.parallel_chm_segmentation(chm, None, mask=~np.isnan(chm),
                                    tile_size=512, overlap=32, n_jobs=8, mode="max_filter", footprint_radius=footprint_radius)

        rows, cols = np.where(tree_mask)
        geometries = []
        heights = []

        for row, col in zip(rows, cols):
            x = transform[2] + col * transform[0] + transform[0] / 2
            y = transform[5] + row * transform[4] + transform[4] / 2
            radius = 0.5 + 0.1 * chm[row, col]  # radius grows with height
            circle = Point(x, y).buffer(radius)
            geometries.append(circle)
            heights.append(chm[row, col])

        gdf = gpd.GeoDataFrame({'height': heights}, geometry=geometries, crs='EPSG:25832')  # Adjust CRS if needed
        gdf.to_file(output_path, driver='GeoJSON')
        print(f"Saved Max Treetops to: {output_path}")
        return gdf

    def get_tree_tops_max(self, chm, footprint_radius=1):
        """Detect local maxima as tree tops using maximum filter"""
        footprint = disk(footprint_radius)
        local_max = maximum_filter(chm, footprint.shape, mode="nearest") == chm
        tree_mask = np.logical_and(local_max, ~np.isnan(chm))
        return tree_mask

    def parallel_chm_segmentation(self,
            chm,
            markers=None,
            mask=None,
            tile_size=512,
            overlap=32,
            n_jobs=8,
            mode="watershed",
            footprint_radius=1,
    ):
        """
        Parallel segmentation or treetop detection on CHM tiles.

        Parameters
        ----------
        chm : np.ndarray
            Canopy height model (float32 or float64).
        markers : np.ndarray, optional
            Marker image for watershed. Required if mode='watershed'.
        mask : np.ndarray, optional
            Boolean mask (default: ~np.isnan(chm)).
        tile_size : int
            Tile size in pixels (default: 512).
        overlap : int
            Overlap in pixels (default: 32).
        n_jobs : int
            Number of parallel workers.
        mode : str
            'watershed' or 'max_filter'.
        footprint_radius : int
            Radius for local maxima detection (used in 'max_filter' mode).

        Returns
        -------
        np.ndarray
            Label or boolean array depending on mode.
            - Watershed: labeled image (int)
            - Max filter: boolean mask of treetop pixels
        """
        if mask is None:
            mask = ~np.isnan(chm)

        H, W = chm.shape
        steps_y = range(0, H, tile_size - overlap)
        steps_x = range(0, W, tile_size - overlap)

        def process_tile(y0, y1, x0, x1, label_offset):
            chm_tile = chm[y0:y1, x0:x1]
            mask_tile = mask[y0:y1, x0:x1]

            if np.all(~mask_tile):
                return None, (y0, y1, x0, x1), label_offset

            if mode == "watershed":
                if markers is None:
                    raise ValueError("markers required for watershed mode")
                markers_tile = markers[y0:y1, x0:x1]
                labels_tile = watershed(-chm_tile, markers_tile, mask=mask_tile)
                labels_tile, _, _ = relabel_sequential(labels_tile)
                return labels_tile, (y0, y1, x0, x1), label_offset

            elif mode == "max_filter":
                footprint = disk(footprint_radius)
                local_max = maximum_filter(chm_tile, footprint.shape, mode="nearest") == chm_tile
                tree_mask = np.logical_and(local_max, mask_tile)
                return tree_mask.astype(np.uint8), (y0, y1, x0, x1), label_offset

            else:
                raise ValueError("Invalid mode: choose 'watershed' or 'max_filter'")

        results = Parallel(n_jobs=n_jobs, prefer="threads", verbose=1)(
            delayed(process_tile)(y0, y1, x0, x1, 0)
            for y0, x0 in product(steps_y, steps_x)
            for y1 in [min(H, y0 + tile_size + overlap)]
            for x1 in [min(W, x0 + tile_size + overlap)]
        )

        # Initialize output
        if mode == "watershed":
            output = np.zeros_like(chm, dtype=np.int32)
            label_offset = 0
        else:
            output = np.zeros_like(chm, dtype=np.uint8)

        for tile_result in results:
            if tile_result is None:
                continue
            labels_tile, (y0, y1, x0, x1), label_offset = tile_result

            if labels_tile is None:
                continue

            # Crop overlap area
            y0c = y0 + overlap if y0 > 0 else y0
            y1c = y1 - overlap if y1 < H else y1
            x0c = x0 + overlap if x0 > 0 else x0
            x1c = x1 - overlap if x1 < W else x1
            labels_crop = labels_tile[
                          (y0c - y0):(y1c - y0),
                          (x0c - x0):(x1c - x0)
                          ]

            if mode == "watershed":
                mask_crop = labels_crop > 0
                labels_crop[mask_crop] += label_offset
                output[y0c:y1c, x0c:x1c][mask_crop] = labels_crop[mask_crop]
                label_offset = output.max()

            else:  # max_filter
                output[y0c:y1c, x0c:x1c] = np.logical_or(
                    output[y0c:y1c, x0c:x1c], labels_crop
                )

        return output
