#--------------------------------------------------------------------------------------------------------------------------------
# Name:        tree_detector
# Purpose:
#
# Author:      jennifer.mcclelland
#
# Created:     2025
# Copyright:   (c) jennifer.mcclelland 2025
# This class uses 2 algorithms to detect highest points of vegetation: Local maxima over a sliding window and Watershed.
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

from scipy.ndimage import maximum_filter
from skimage.morphology import disk
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
from skimage.morphology import remove_small_objects

from ld_modules.geotiff_creator import GeoTiffCreator
from ld_modules.las_to_file_creator import LasToFileCreator

class PlantDetector:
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
            x, y, z, las.x, las.y, chm_raster_path, chm_plot_path, "nearest", False, self.rgb_nan, 0.2, 5000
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
        labels = watershed(-chm, markers, mask=~np.isnan(chm))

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
        tree_mask = self._get_tree_tops_max(chm, footprint_radius)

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

    # Helper methods
    def _get_tree_tops_max(self, chm, footprint_radius=1):
        """Detect local maxima as tree tops using maximum filter"""
        footprint = disk(footprint_radius)
        local_max = maximum_filter(chm, footprint.shape, mode="nearest") == chm
        tree_mask = np.logical_and(local_max, ~np.isnan(chm))
        return tree_mask
