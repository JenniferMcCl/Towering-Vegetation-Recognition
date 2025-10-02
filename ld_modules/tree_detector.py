import os
import laspy
import io
import psycopg2

import numpy as np
import geopandas as gpd
import pandas as pd

import rasterio
from shapely.geometry import Point, Polygon
from rasterio.features import shapes

from scipy.ndimage import maximum_filter
from skimage.morphology import disk
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
from skimage.morphology import remove_small_objects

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

    def las_to_chm_from_normalized(self, las_path, chm_path, chm_plot_path, showplot=True):
        """
        Generate CHM from a normalized LAS file by gridding max height per cell.
        Includes saving, plotting, and filtering by min/max height.
        """

        las = laspy.read(las_path)
        x, y, z = las.x, las.y, las.z
        classes = las.classification

        # Filter unrealistic heights
        valid_mask = (z >= 0) & (z <= self.max_tree_height)
        x, y, z, classes = x[valid_mask], y[valid_mask], z[valid_mask], classes[valid_mask]

        # Optional vegetation class filter
        if self.use_class_filter:
            mask = np.isin(classes, list(self.vegetation_classes))
            x, y, z = x[mask], y[mask], z[mask]

        # Grid setup
        width, height, col, row, x_shifted, y_shifted, transform = LasToFileCreator.get_raster_and_shifted(
            x, y, self.resolution
        )

        df = pd.DataFrame({"row": row, "col": col, "z": np.asarray(z).astype(float)})

        # CHM = maximum z (height) per cell
        chm_df = df.groupby(["row", "col"])["z"].max().reset_index()
        chm = np.full((height, width), np.nan, dtype=np.float32)
        chm[chm_df["row"], chm_df["col"]] = chm_df["z"]

        # Apply thresholds
        chm[(chm < 0) | (chm > self.max_tree_height)] = np.nan
        chm[chm < self.min_tree_height] = np.nan

        # Interpolate NaNs if needed
        chm_filled = LasToFileCreator.krige_fill(chm)

        # Apply nodata
        chm_filled = np.where(np.isnan(chm_filled), self.rgb_nan, chm_filled).astype(np.float32)

        # Save CHM raster
        with rasterio.open(
                chm_path,
                "w",
                driver="GTiff",
                height=height,
                width=width,
                count=1,
                dtype="float32",
                crs="EPSG:25832",
                transform=transform,
                nodata=self.rgb_nan,
        ) as dst:
            dst.write(chm_filled, 1)
            dst.update_tags(
                1,
                STATISTICS_MINIMUM=float(np.nanmin(chm)) if np.any(~np.isnan(chm)) else 0,
                STATISTICS_MAXIMUM=float(np.nanmax(chm)) if np.any(~np.isnan(chm)) else 0,
            )

        print(f"CHM saved as raster to {chm_path}")

        # Plot Raster
        fig, ax = plt.subplots()
        im = ax.imshow(chm_filled, extent=(x.min(), x.max(), y.min(), y.max()), origin="lower")
        cbar = fig.colorbar(im, ax=ax, label="Canopy Height (m)")
        ax.set_title("CHM from Normalized LAS")
        fig.savefig(chm_plot_path, dpi=300, bbox_inches="tight")

        print(f"CHM saved as plot to {chm_plot_path}")

        if showplot:
            plt.show()

        plt.close(fig)
        return chm, transform

    def las_to_interp_chm(self, las_path, chm_path, chm_plot_path, showplot=True):
        """Generate CHM from LAS file by gridding DSM - DTM and optionally save GeoTIFF"""

        las = laspy.read(las_path)
        x, y, z = las.x, las.y, las.z
        classes = las.classification

        # Filter by height
        valid_mask = z <= self.max_tree_height
        x, y, z, classes = x[valid_mask], y[valid_mask], z[valid_mask], classes[valid_mask]

        # Optional vegetation class filter
        if self.use_class_filter:
            mask = np.isin(classes, list(self.vegetation_classes))
            x, y, z = x[mask], y[mask], z[mask]

        width, height, col, row, x_shifted, y_shifted, transform = LasToFileCreator.get_raster_and_shifted(
            x, y, self.resolution
        )

        df = pd.DataFrame({"row": row, "col": col, "z": np.asarray(z).astype(float)})

        # DSM (max z per cell)
        dsm_df = df.groupby(["row", "col"])["z"].max().reset_index()
        dsm = np.full((height, width), np.nan, dtype=np.float32)
        dsm[dsm_df["row"], dsm_df["col"]] = dsm_df["z"]

        # DTM (min z per cell)
        dtm_df = df.groupby(["row", "col"])["z"].min().reset_index()
        dtm = np.full((height, width), np.nan, dtype=np.float32)
        dtm[dtm_df["row"], dtm_df["col"]] = dtm_df["z"]

        # CHM
        chm = dsm - dtm
        chm[(chm < -150) | (chm > 150)] = np.nan
        chm[chm < self.min_tree_height] = np.nan

        # Interpolate NaNs if needed
        chm_filled = LasToFileCreator.interpolate_nans_ground_values(chm)

        # Apply nodata value
        chm_filled = np.where(np.isnan(chm_filled), self.rgb_nan, chm_filled).astype(np.float32)

        # Save CHM raster
        with rasterio.open(
                chm_path,
                "w",
                driver="GTiff",
                height=height,
                width=width,
                count=1,
                dtype="float32",
                crs="EPSG:25832",
                transform=transform,
                nodata=self.rgb_nan,
        ) as dst:
            dst.write(chm_filled, 1)
            dst.update_tags(1, STATISTICS_MINIMUM=np.nanmin(chm), STATISTICS_MAXIMUM=np.nanmax(chm))

        # Create in-memory copy for DB insertion
        memfile = io.BytesIO()
        with rasterio.open(
                memfile,
                "w",
                driver="GTiff",
                height=height,
                width=width,
                count=1,
                dtype="float32",
                crs="EPSG:25832",
                transform=transform,
                nodata=self.rgb_nan,
        ) as dst:
            dst.write(chm_filled, 1)

        print(f"CHM saved to {chm_path}")
        #LasToFileCreator.plot_and_save(x, y, z, chm_plot_path, showplot=showplot)

        memfile.seek(0)
        return chm, transform, psycopg2.Binary(memfile.read())

    def load_chm(self, chm_path, nodata_value=None, min_tree_height=None):
        with rasterio.open(chm_path) as src:
            chm = src.read(1).astype(np.float32)
            transform = src.transform
            nodata = src.nodata if nodata_value is None else nodata_value

        # Restore NaNs from nodata
        if nodata is not None:
            chm = np.where(chm == nodata, np.nan, chm)

        # Restore height threshold (if you want the same masking)
        if min_tree_height is not None:
            chm[chm < min_tree_height] = np.nan

        return chm, transform

    def get_tree_tops_max(self, chm, footprint_radius=1):
        """Detect local maxima as tree tops using maximum filter"""
        footprint = disk(footprint_radius)
        local_max = maximum_filter(chm, footprint.shape, mode='nearest') == chm
        tree_mask = np.logical_and(local_max, ~np.isnan(chm))
        return tree_mask

    def detect_tree_tops_by_watershed(self, chm, min_distance=1, min_tree_height=3.0, geojson_path="", transform=None):
        """Detect local maxima as tree tops using maximum filter"""
        coordinates = peak_local_max(chm, min_distance=min_distance, threshold_abs=min_tree_height, exclude_border=False)
        markers = np.zeros_like(chm, dtype=int)
        for i, (r, c) in enumerate(coordinates, start=1):
            markers[r, c] = i

        # Step 2: Watershed on -CHM to grow from peaks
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
        gdf.to_file(geojson_path, driver='GeoJSON')
        print(f"Saved Watershed Treetops to: {geojson_path}")
        return gdf


    def detect_tree_top_by_max(self, chm, transform, output_path):
        """Detect local maxima as tree tops using maximum filter and create geojsons"""
        tree_mask = self.get_tree_tops_max(chm)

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

    def create_tree_tops(self, path, output_geojson, watershed=True, int_nan=--32768):
        """Main entry point: generate CHM, detect trees, and export GeoJSON"""

        path_r = path.replace(".las", ".tiff")
        path_p = path.replace(".las", ".png")
        ext = os.path.splitext(path)[1].lower()
        if ext in ['.las', '.laz']:
            chm, transform, b = self.las_to_interp_chm(path, path_r, path_p, showplot=True)
        else:
            raise ValueError("Unsupported file format")

        gdf = None
        if watershed:
            self.detect_tree_tops_by_watershed(chm, 2, self.min_tree_height, output_geojson , transform)
        else:
            self.detect_tree_top_by_max(chm, transform, output_geojson)
        return gdf
