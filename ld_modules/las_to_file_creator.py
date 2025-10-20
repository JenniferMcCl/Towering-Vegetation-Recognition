#--------------------------------------------------------------------------------------------------------------------------------
# Name:        las_to_file_creator
# Purpose:
#
# Author:      jennifer.mcclelland
#
# Created:     2025
# Copyright:   (c) jennifer.mcclelland 2025
#
#--------------------------------------------------------------------------------------------------------------------------------

from psycopg2 import Binary
import subprocess
import tempfile
import json
import time
import re
import os
from pathlib import Path

# Imports for (georeferenced) data processing
from shapely.geometry import mapping, box
import numpy as np
import pandas as pd
import geopandas as gpd
import geojson
import laspy

# For interpolation
import torch
import torch.nn.functional as F
from scipy.interpolate import RegularGridInterpolator, griddata

# For Multithread computation
import dask.array as da
import dask.dataframe as dpd
import dask_geopandas as dgpd
from joblib import Parallel, delayed

# Imports for vector and raster access and display
import rasterio
from rasterio.transform import from_origin
import shapely
from shapely.geometry import shape

# Imports for image processing and display
from skimage import io as sk_io
from skimage.exposure import match_histograms

import matplotlib.pyplot as plt

class LasToFileCreator:

    @staticmethod
    def create_las_bb_geojson(path_to_las, path_to_geojson):

        las = laspy.read(path_to_las)
        points_xy = np.vstack((las.x, las.y)).T

        points_xy = np.array(points_xy)  # Nx2 array

        min_x, min_y = points_xy.min(axis=0)
        max_x, max_y = points_xy.max(axis=0)

        bbox = box(min_x, min_y, max_x, max_y)

        geojson_polygon = geojson.Feature(
            geometry=mapping(bbox),
            properties={}
        )

        with open(path_to_geojson, "w") as f:
            geojson.dump(geojson_polygon, f)

        print(f"GeoJSON polygon saved as {path_to_geojson}")
        return bbox

    @staticmethod
    def get_bbox_from_geojson(path):
        """
        Load a GeoJSON file (Feature or FeatureCollection)
        and return the bounding box of the first feature.

        Parameters
        ----------
        path : str or Path
            Path to the GeoJSON file.

        Returns
        -------
        tuple
            (min_x, min_y, max_x, max_y)
        """
        with open(path, "r") as f:
            data = geojson.load(f)

        # Handle both Feature and FeatureCollection
        if data["type"] == "FeatureCollection":
            geom = shape(data["features"][0]["geometry"])
        elif data["type"] == "Feature":
            geom = shape(data["geometry"])
        else:
            raise ValueError(f"Unsupported GeoJSON type: {data['type']}")

        return geom.bounds

    @staticmethod
    def get_las_info(las_path):
        """
        Extracts lat tile ID, lon tile ID, EPSG, timestamp, and point count from a LAS/LAZ file.

        Parameters
        ----------
        las_path : str or Path
            Path to the .las or .laz file.

        Returns
        -------
        tuple
            (lat_tile_id, lon_tile_id, epsg_code, timestamp, point_count)
        """
        las_path = Path(las_path)

        # --- Extract tile IDs from filename ---
        # Example: "1km_543_5931.laz" → lon=543, lat=5931
        match = re.search(r"_(\d+)_(\d+)", las_path.stem)
        if not match:
            raise ValueError(f"Cannot parse tile IDs from filename: {las_path.name}")
        lon_tile_id, lat_tile_id = int(match.group(1)), int(match.group(2))

        # --- Read LAS file ---
        with laspy.open(las_path) as f:
            header = f.header
            epsg_code = header.parse_crs().to_epsg() if header.parse_crs() else None
            timestamp = header.creation_date  # datetime.date object
            point_count = header.point_count

        return lat_tile_id, lon_tile_id, epsg_code, timestamp, point_count

    @staticmethod
    def las_to_rgb_geotiff(las_path: str, output_tiff_path: str,
                           downscale: bool = True, down_scale_factor: float = 1.0):
        """
        Converts a LAS file to a GeoTIFF with optional gamma correction and color smoothing.
        RGB bands and Height band.

        Parameters:
            las_path (str): Path to LAS file.
            output_tiff_path (str): Output GeoTIFF path.
            downscale (bool): Whether to downscale.
            down_scale_factor (float): Factor for downscaling.
        """
        las = laspy.read(las_path)
        x, y, z = las.x, las.y, las.z

        if hasattr(las, 'red') and hasattr(las, 'green') and hasattr(las, 'blue'):
            r = las.red
            g = las.green
            b = las.blue
            max_rgb = 65535 if r.max() > 255 else 255
            r = (r / max_rgb * 255).astype(np.uint8)
            g = (g / max_rgb * 255).astype(np.uint8)
            b = (b / max_rgb * 255).astype(np.uint8)
        else:
            print("⚠️ No RGB data found. Using white.")
            r = np.full_like(x, 255, dtype=np.uint8)
            g = np.full_like(y, 255, dtype=np.uint8)
            b = np.full_like(z, 255, dtype=np.uint8)

        width, height, col, row, x_shifted, y_shifted, transform = LasToFileCreator.get_raster_and_shifted(x, y,
                                                                                                           down_scale_factor,
                                                                                                           downscale)
        img_r = np.zeros((height, width), dtype=np.float32)
        img_g = np.zeros((height, width), dtype=np.float32)
        img_b = np.zeros((height, width), dtype=np.float32)

        img_r[row, col] = r
        img_g[row, col] = g
        img_b[row, col] = b

        assert img_r.shape == (height, width)
        assert img_g.shape == (height, width)
        assert img_b.shape == (height, width)

        img_r = np.clip(img_r, 0, 255).astype(np.uint8)
        img_g = np.clip(img_g, 0, 255).astype(np.uint8)
        img_b = np.clip(img_b, 0, 255).astype(np.uint8)
        img_combined = np.stack([img_r, img_g, img_b], axis=0)  # Shape: (3, height, width)

        os.makedirs(os.path.dirname(output_tiff_path), exist_ok=True)

        with rasterio.open(
                output_tiff_path,
                'w',
                driver='GTiff',
                height=height,
                width=width,
                count=3,
                dtype=rasterio.uint8,
                transform=transform,
                crs='EPSG:25832'
        ) as dst:
            dst.write(img_combined)
            dst.update_tags(1, description='Red (gamma corrected)')
            dst.update_tags(2, description='Green (gamma corrected)')
            dst.update_tags(3, description='Blue (gamma corrected)')

        print(f"Saved GeoTIFF to {output_tiff_path}")

    @staticmethod
    def create_norm_las_and_interp_dem_img(old_las_path, new_las_path, dem_plot_path, dem_plot_path_p):
        """
        Generates a normalized LAS file (ground height subtracted).
        Interpolates between ground points (class 2).
        Visualizes DEM for inspection.
        """
        las = laspy.read(old_las_path)
        ground_mask = las.classification == 2
        x, y, z = las.x[ground_mask], las.y[ground_mask], las.z[ground_mask]

        ground_z, raster = LasToFileCreator.create_interp_las_save_raster_and_plot(x, y, z, las.x, las.y, dem_plot_path, dem_plot_path_p, "nearest", True)

        invalid = np.isnan(ground_z)
        print(f"Invalid ground_z points: {np.sum(invalid)}")
        ground_z[invalid] = 0

        print(f"DEM min/max: {ground_z.min()}, {ground_z.max()}")

        print(f"Original z min/max: {las.z.min()}, {las.z.max()}")

        las.z = las.z - ground_z
        print(f"Normalized DEM z min/max: {las.z.min()}, {las.z.max()}")

        las.write(new_las_path)
        print(f"Saved normalized LAS file to {new_las_path}")

    # Helpers for DEM and raster creation
    @staticmethod
    def create_interp_las_save_raster_and_plot_old(x, y, z, x_las, y_las, dem_raster_path, dem_plot_path, i_type="linear", interp_las= False):

        start = time.time()
        print(f"Number of ground points: {len(x)}")

        pdf = pd.DataFrame({
            "x": np.asarray(x).astype(float),  # your LiDAR point coordinates
            "y": np.asarray(y).astype(float),
            "z": np.asarray(z).astype(float)
        })

        pdf = pdf.dropna(subset=["z"])

        # Define your grid resolution
        res = 0.2  # meters per pixel, for example

        # Compute integer row/col indices
        pdf["col"] = ((pdf["x"] - pdf["x"].min()) / res).astype(int)
        pdf["row"] = ((pdf["y"].max() - pdf["y"]) / res).astype(int)  # invert y for image convention

        # Keep only the highest z per pixel
        z_max = pdf.sort_values("z").drop_duplicates(subset=["row", "col"], keep="last")

        # Convert back to x, y, z arrays
        x_unique = pdf["x"].min() + z_max["col"].values * res
        y_unique = pdf["y"].max() - z_max["row"].values * res
        z_unique = z_max["z"].values

        print(f"Reduced to {len(z_unique)} pixels with max z per cell")

        # Create interpolation grid
        ny, nx = 5000, 5000  # adjust if you want
        x_lin = np.linspace(x.min(), x.max(), nx)
        y_lin = np.linspace(y.min(), y.max(), ny)
        grid_x, grid_y = np.meshgrid(x_lin, y_lin)

        # Interpolate missing pixels (in chunks)
        n_jobs = 24
        n_chunks = 8
        rows = np.linspace(0, grid_x.shape[0], n_chunks + 1, dtype=int)
        print(f"Interpolation will be done in {n_chunks} chunks with row indices: {rows}")

        results = Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(LasToFileCreator.interp_chunk)(
                rows[i], rows[i + 1], grid_x, grid_y, x_unique, y_unique, z_unique, i_type
            )
            for i in range(n_chunks)
        )

        # Stack results back into full DEM
        dem_parallel = np.vstack(results)

        end = time.time()
        print(f"Time taken for interpolation: {end - start:.2f} seconds")

        print(f"Saving DEM raster to {dem_raster_path}")
        dem_raster = dem_parallel[::-1, :]
        LasToFileCreator.save_as_raster(dem_raster, x, y, dem_raster_path)
        print(f"Saving DEM plot to {dem_plot_path}")
        LasToFileCreator.save_as_plot(dem_parallel, x, y, dem_plot_path)

        if interp_las:
            interp = RegularGridInterpolator((y_lin, x_lin), dem_parallel,
                                             bounds_error=False, fill_value=np.nan)

            coords_xy = np.vstack((y_las, x_las)).T
            ground_z = interp(coords_xy)
            print(f"Ground_z stats: min={np.nanmin(ground_z)}, max={np.nanmax(ground_z)}, nans={np.sum(np.isnan(ground_z))}")
            return ground_z, dem_raster
        else:
            return None, dem_raster

    @staticmethod
    def create_interp_las_save_raster_and_plot(
            x, y, z, x_las, y_las, dem_raster_path, dem_plot_path,
            i_type="linear", interp_las=False, no_data=-9999, mask_classes=None, las_classes=None
    ):
        """
        Optionally mask points by vegetation (or other classes) before interpolation.

        Parameters:
            mask_classes: list or set of class IDs to keep (optional)
            las_classes: array of point classes (needed if mask_classes is not None)
        """

        start = time.time()
        print(f"Number of original points: {len(x)}")

        res = 0.2
        nx, ny = 5000, 5000

        # --- Optional masking ---
        if mask_classes is not None and las_classes is not None:
            mask = np.isin(las_classes, mask_classes) & (z >= 0)
            x = x[mask]
            y = y[mask]
            z = z[mask]
            print(f"After masking, {len(x)} points remain")

        # --- Prepare DataFrame for max z per cell ---
        pdf = pd.DataFrame({
            "x": np.asarray(x).astype(float),
            "y": np.asarray(y).astype(float),
            "z": np.asarray(z).astype(float)
        })

        pdf = pdf.dropna(subset=["z"])

        # Compute integer row/col indices for raster
        x_min_full, x_max_full = x_las.min(), x_las.max()
        y_min_full, y_max_full = y_las.min(), y_las.max()

        pdf["col"] = ((pdf["x"] - x_min_full) / res).astype(int)
        pdf["row"] = ((y_max_full - pdf["y"]) / res).astype(int)  # invert y

        # Keep highest z per cell
        z_max = pdf.sort_values("z").drop_duplicates(subset=["row", "col"], keep="last")
        x_unique = x_min_full + z_max["col"].values * res
        y_unique = y_max_full - z_max["row"].values * res
        z_unique = z_max["z"].values

        print(f"Reduced to {len(z_unique)} pixels with max z per cell")

        # --- Create fixed interpolation grid over full LAS extent ---
        x_lin = np.linspace(x_min_full, x_max_full, nx)
        y_lin = np.linspace(y_min_full, y_max_full, ny)
        grid_x, grid_y = np.meshgrid(x_lin, y_lin)

        # --- Interpolate in chunks ---
        n_jobs = 24
        n_chunks = 8
        rows = np.linspace(0, grid_x.shape[0], n_chunks + 1, dtype=int)
        print(f"Interpolation will be done in {n_chunks} chunks with row indices: {rows}")

        results = Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(LasToFileCreator.interp_chunk)(
                rows[i], rows[i + 1], grid_x, grid_y, x_unique, y_unique, z_unique, i_type
            )
            for i in range(n_chunks)
        )

        dem_parallel = np.vstack(results)

        # --- Fill empty pixels with nodata_value ---
        dem_parallel = np.where(np.isnan(dem_parallel), no_data, dem_parallel)

        end = time.time()
        print(f"Time taken for interpolation: {end - start:.2f} seconds")

        # --- Save raster and plot ---
        dem_raster = dem_parallel[::-1, :]  # flip y for image convention
        print(f"Saving DEM raster to {dem_raster_path}")
        LasToFileCreator.save_as_raster(dem_raster, x_las, y_las, dem_raster_path)
        print(f"Saving DEM plot to {dem_plot_path}")
        LasToFileCreator.save_as_plot(dem_parallel, x_las, y_las, dem_plot_path)

        # --- Optional interpolation back to LAS points ---
        if interp_las:
            interp = RegularGridInterpolator((y_lin, x_lin), dem_parallel,
                                             bounds_error=False, fill_value=np.nan)
            coords_xy = np.vstack((y_las, x_las)).T
            ground_z = interp(coords_xy)
            print(
                f"Ground_z stats: min={np.nanmin(ground_z)}, max={np.nanmax(ground_z)}, nans={np.sum(np.isnan(ground_z))}")
            return ground_z, dem_raster
        else:
            return None, dem_raster

    @staticmethod
    def save_as_raster(dem_scaled_m, x, y, dem_raster_path):
        width, height, col, row, x_shifted, y_shifted, transform = LasToFileCreator.get_raster_and_shifted(x, y, 0.2,
                                                                                                           True)

        with rasterio.open(
                dem_raster_path,
                'w',
                driver='GTiff',
                height=height,
                width=width,
                count=1,
                dtype=dem_scaled_m.dtype,
                crs="EPSG:25832",
                transform=transform,
                nodata_value=-32768
        ) as dst:
            dst.write(dem_scaled_m, 1)

        print(f"Raster saved to {dem_raster_path}")

    @staticmethod
    def save_as_plot(dem_scaled_cm, x, y, dem_plot_path):
        fig, ax = plt.subplots()

        im = ax.imshow(dem_scaled_cm, extent=(x.min(), x.max(), y.min(), y.max()), origin="lower")
        cbar = fig.colorbar(im, ax=ax, label="Elevation (m)")
        ax.set_title(f"Interpolated Raster from Ground Points")
        fig.savefig(dem_plot_path, dpi=300, bbox_inches="tight")

        print(f"Plot saved to {dem_plot_path}")

        # Always close to free memory and reset state
        plt.close(fig)

    @staticmethod
    def interpolate_nans_ground_values(arr):
        """
        Fills NaNs in a 2D array using 3×3 mean filter (PyTorch GPU accelerated).
        """
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        t = torch.tensor(arr, dtype=torch.float32, device=device)
        mask = ~torch.isnan(t)

        t_filled = torch.nan_to_num(t, nan=0.0)
        mask_f = mask.float()

        kernel = torch.ones((1, 1, 3, 3), device=device)
        t_sum = F.conv2d(t_filled.unsqueeze(0).unsqueeze(0), kernel, padding=1)
        m_sum = F.conv2d(mask_f.unsqueeze(0).unsqueeze(0), kernel, padding=1)

        filled = torch.where(mask, t, t_sum / torch.clamp(m_sum, min=1))
        return filled.squeeze().cpu().numpy()

    @staticmethod
    def interp_chunk(i_start, i_end, grid_x, grid_y, x, y, z, i_type="linear"):
        """Interpolate one chunk of rows of the grid."""

        xi = grid_x[i_start:i_end, :]
        yi = grid_y[i_start:i_end, :]
        dem_chunk = griddata(
            points=np.column_stack((x, y)),
            values=z,
            xi=(xi, yi),
            method=i_type
        )
        return dem_chunk

    @staticmethod
    def get_raster_and_shifted(x, y, down_scale_factor=0.5, downscale=True):
        x_shifted = x - x.min()
        y_shifted = y - y.min()
        pixel_size = 1.0 * down_scale_factor if downscale else 1.0

        width = int(np.ceil(x_shifted.max() / pixel_size))
        height = int(np.ceil(y_shifted.max() / pixel_size))

        print(f"Output image: {width} x {height} pixels (pixel size: {pixel_size} m)")

        # Convert coordinates to pixel indices
        col = np.floor(x_shifted / pixel_size).astype(int)
        row = height - np.floor(y_shifted / pixel_size).astype(int) - 1

        # Clip to valid range
        col = np.clip(col, 0, width - 1)
        row = np.clip(row, 0, height - 1)

        # Create raster transform (top-left origin)
        transform = from_origin(x.min(), y.max(), pixel_size, pixel_size)

        return width, height, col, row, x_shifted, y_shifted, transform

    @staticmethod
    def predictions_to_geospatial(predictions, raster_path):
        """This is incase a deepforest result is not georeferenced. It will be georeferenced to the given rasterpath crs."""

        with rasterio.open(raster_path) as src:
            transform = src.transform
            crs = src.crs

            geoms = []

            for _, row in predictions.iterrows():
                # Get corners in pixel coordinates
                xmin_pix, ymin_pix = row['xmin'], row['ymin']
                xmax_pix, ymax_pix = row['xmax'], row['ymax']

                # Convert pixel coordinates to map coordinates
                xmin, ymax = rasterio.transform.xy(transform, ymin_pix, xmin_pix)  # ymin_pix=row, xmin_pix=col
                xmax, ymin = rasterio.transform.xy(transform, ymax_pix, xmax_pix)

                # Create shapely polygon (bounding box in map coordinates)
                geom = shapely.geometry.box(xmin, ymin, xmax, ymax)
                geoms.append(geom)

        # Create GeoDataFrame
        gdf = gpd.GeoDataFrame(predictions.copy(), geometry=geoms, crs=crs)

        return gdf, transform

    # These are helper methods to prepare data for image processing
    @staticmethod
    def ensure_rgb(image):
        """Ensure the image has exactly 3 channels (RGB)."""
        if image.ndim == 2:  # Grayscale to RGB
            return np.stack([image] * 3, axis=-1)
        elif image.shape[2] == 4:  # RGBA to RGB
            return image[:, :, :3]
        elif image.shape[2] == 3:
            return image
        else:
            raise ValueError(f"Unexpected image shape: {image.shape}")

    @staticmethod
    def compare_geotiffs(tiff_path1, tiff_path2, show_histogram=True):
        """
        Compares two RGB GeoTIFFs on size, brightness, contrast, and histogram.

        Args:
            tiff_path1 (str): Path to the first GeoTIFF.
            tiff_path2 (str): Path to the second GeoTIFF.
            show_histogram (bool): Whether to plot brightness histograms.
        """

        def load_tiff_rgb(path):
            if not os.path.exists(path):
                raise FileNotFoundError(f"GeoTIFF not found: {path}")
            with rasterio.open(path) as src:
                red = src.read(1)
                green = src.read(2)
                blue = src.read(3)
                arr = np.stack([red, green, blue], axis=-1)
            brightness = arr.mean(axis=2)
            print(f"\n--- File: {os.path.basename(path)} ---")
            print(f"Shape (H, W, C): {arr.shape}")
            print(f"Pixel range: {arr.min()} to {arr.max()}")
            print(f"Mean brightness: {brightness.mean():.2f}")
            print(f"Brightness stddev: {brightness.std():.2f}")
            print(f"Aspect ratio: {arr.shape[1] / arr.shape[0]:.3f}")
            return arr, brightness

        arr1, brightness1 = load_tiff_rgb(tiff_path1)
        arr2, brightness2 = load_tiff_rgb(tiff_path2)

        if show_histogram:
            plt.figure(figsize=(10, 4))
            plt.hist(brightness1.flatten(), bins=50, alpha=0.5, label='Image 1')
            plt.hist(brightness2.flatten(), bins=50, alpha=0.5, label='Image 2')
            plt.xlabel("Brightness")
            plt.ylabel("Pixel Count")
            plt.title("Brightness Histogram Comparison")
            plt.legend()
            plt.show()

        print("\n✅ GeoTIFF comparison complete.")

    @staticmethod
    def match_geotiff_histogramm(input_path, ref_path, output_path):
        """
        Prepares a GeoTIFF RGB image for DeepForest by applying gamma correction and optional histogram matching.

        Parameters:
            input_path (str): Path to the input RGB GeoTIFF.
            ref_path (str): Path to the reference RGB GeoTIFF.
            output_path (str): Where to save the adjusted GeoTIFF.
        """

        def read_rgb(path):
            with rasterio.open(path) as src:
                r = src.read(1)
                g = src.read(2)
                b = src.read(3)
                profile = src.profile
            rgb = np.stack([r, g, b], axis=-1).astype(np.float32)
            return rgb, profile

        input_rgb, profile = read_rgb(input_path)
        ref_rgb, _ = read_rgb(ref_path)

        input_rgb_int = input_rgb.astype(np.int64)

        input_rgb = match_histograms(input_rgb_int, ref_rgb, channel_axis=-1).astype(np.uint8)

        profile.update(count=3, dtype='uint8')
        with rasterio.open(output_path, 'w', **profile) as dst:
            for i in range(3):
                dst.write(input_rgb[:, :, i], i + 1)

        print(f"✅ Prepared GeoTIFF saved to: {output_path}")
        return output_path

    @staticmethod
    def compare_images(image_path1, image_path2, show_histogram=True):
        """
        Compares two images by checking size, channels, pixel range, average brightness, and histogram.

        Args:
            image_path1 (str): Path to the first image (e.g. DeepForest sample).
            image_path2 (str): Path to your image.
            show_histogram (bool): Whether to display brightness histograms.
        """

        def load_and_check(path):
            if not os.path.exists(path):
                raise FileNotFoundError(f"Image not found: {path}")
            img = Image.open(path).convert("RGB")  # Ensure 3 channels

            arr = np.array(img)
            brightness = arr.mean(axis=2)  # Per-pixel average brightness

            print(f"\n--- Image: {os.path.basename(path)} ---")
            print(f"Size (W x H): {img.size}")
            print(f"Array shape (H x W x C): {arr.shape}")
            print(f"Pixel value range: {arr.min()} to {arr.max()}")
            print(f"Average brightness: {brightness.mean():.2f}")
            print(f"Brightness stddev (contrast estimate): {brightness.std():.2f}")
            print(f"Aspect ratio: {img.size[0] / img.size[1]:.3f}")
            print(img.info)

            return arr, brightness

        # Load and analyze both images
        arr1, brightness1 = load_and_check(image_path1)
        print("This is the brightness array: ", brightness1.flatten())
        arr2, brightness2 = load_and_check(image_path2)
        print("This is the brightness array: ", brightness2.flatten())

        # Plot histograms
        if show_histogram:
            plt.figure(figsize=(10, 4))
            plt.hist(brightness1.flatten(), bins=50, alpha=0.5, label='Sample Image')
            plt.hist(brightness2.flatten(), bins=50, alpha=0.5, label='Your Image')
            plt.xlabel("Brightness (0-255)")
            plt.ylabel("Pixel Count")
            plt.legend()
            plt.title("Brightness Histogram Comparison")
            plt.show()

        print("\n✅ Comparison complete. Please paste the output here.")

    @staticmethod
    def match_image_histogramm(input_image_path, reference_image_path, output_image_path):
        """
        Adjusts input image for DeepForest processing by:
        - Matching histogram to reference image.
        - Saving result as PNG.

        Parameters:
        - input_image_path: Path to your (problematic) image.
        - reference_image_path: Path to reference image that works well.
        - output_image_path: Path to save adjusted PNG.
        """

        # Load images
        input_img = sk_io.imread(input_image_path)
        ref_img = sk_io.imread(reference_image_path)

        # Ensure uint8
        input_img = input_img.astype(np.uint8)
        ref_img = ref_img.astype(np.uint8)

        input_img = LasToFileCreator.ensure_rgb(input_img)
        ref_img = LasToFileCreator.ensure_rgb(ref_img)
        input_img = match_histograms(input_img, ref_img, channel_axis=-1).astype(np.uint8)

        plt.imsave(output_image_path, input_img)
        print(f"✅ Adjusted image saved to {output_image_path}")

        return output_image_path

    @staticmethod
    def las_to_pcpatch(las_path, schema_id):
        tmpfile = tempfile.NamedTemporaryFile(delete=False)
        tmpfile.close()

        # PDAL pipeline to WKB output
        pipeline = [
            {
                "type": "readers.las",
                "filename": las_path
            },
            {
                "type": "writers.pgpointcloud",
                "compression": "none",
                "schema": schema_id,
                "pcid": schema_id,
                "output_type": "patch",
                "filename": tmpfile.name
            }
        ]
        subprocess.run(["pdal", "pipeline", "-"], input=json.dumps(pipeline), text=True)

        with open(tmpfile.name, "rb") as f:
            data = f.read()

        os.remove(tmpfile.name)
        return Binary(data)  # ready for psycopg2 insert

    # These are methods working on dash arrays, not tested
    @staticmethod
    def las_to_geotiff_dask(las_path, output_tiff_path, resolution=1.0, include_height=True, include_vi=True,
                            crs="EPSG:25832"):
        """
        Converts a LAS/LAZ file to a multi-band GeoTIFF using Dask for efficient processing.

        This function creates a raster from a point cloud by selecting the highest point
        in each pixel cell (a "pit-free" method). It can include RGB, height (Z),
        and several vegetation index bands.

        Args:
            las_path (str): Path to the input LAS or LAZ file.
            output_tiff_path (str): Path to save the output GeoTIFF file.
            resolution (float, optional): The resolution of the output raster in the point cloud's units. Defaults to 1.0.
            include_height (bool, optional): If True, includes a band with the maximum Z value. Defaults to True.
            include_vi (bool, optional): If True, calculates and includes vegetation index bands. Defaults to True.
            crs (str, optional): The Coordinate Reference System for the output GeoTIFF. Defaults to "EPSG:25832".
        """
        # --- 1. Read LAS data and copy to in-memory NumPy arrays ---
        print("Reading LAS file...")
        with laspy.open(las_path) as f:
            las = f.read()

        # **FIX APPLIED HERE**
        # Explicitly copy laspy's ScaledArrayView objects to in-memory NumPy arrays.
        # This resolves the AttributeError by creating standard arrays that have the
        # .nbytes attribute and are ready for processing with Dask.
        print("Copying point data to memory...")
        x = np.array(las.x, copy=True)
        y = np.array(las.y, copy=True)
        z = np.array(las.z, copy=True)
        red = np.array(las.red, copy=True).astype(np.float32)
        green = np.array(las.green, copy=True).astype(np.float32)
        blue = np.array(las.blue, copy=True).astype(np.float32)
        print("LAS data copied to NumPy arrays.")

        # --- 2. Normalize RGB data ---
        if np.any(red > 255):
            print("Normalizing 16-bit RGB to 8-bit scale (0-255).")
            red = (red / 65535.0) * 255.0
            green = (green / 65535.0) * 255.0
            blue = (blue / 65535.0) * 255.0

        # --- 3. Define Raster Grid ---
        x_min, y_min, x_max, y_max = las.header.x_min, las.header.y_min, las.header.x_max, las.header.y_max
        width = int(np.ceil((x_max - x_min) / resolution))
        height = int(np.ceil((y_max - y_min) / resolution))
        transform = from_origin(x_min, y_max, resolution, resolution)

        # --- 4. Create and Process Dask DataFrame ---
        col_indices = np.floor((x - x_min) / resolution).astype(np.int32)
        row_indices = np.floor((y_max - y) / resolution).astype(np.int32)

        point_data = {
            "col": col_indices, "row": row_indices,
            "r": red, "g": green, "b": blue, "z": z
        }

        # This calculation will now work correctly
        total_bytes = sum(arr.nbytes for arr in point_data.values())
        npartitions = max(1, int(np.ceil(total_bytes / (256 * 1e6))))  # Target ~256MB partitions
        print(f"Creating Dask DataFrame with {npartitions} partitions.")
        df = dpd.from_dict(point_data, npartitions=npartitions)

        df = df[(df['row'] >= 0) & (df['row'] < height) & (df['col'] >= 0) & (df['col'] < width)]

        print("Finding highest point per pixel using Dask...")
        idx_max_z = df.groupby(['row', 'col']).z.idxmax()
        df_highest = df.loc[idx_max_z]

        print("Computing results...")
        highest_points_pd = df_highest.compute()
        print("Dask computation finished.")

        # --- 5. Create Rasters from Results ---
        print("Populating raster bands...")
        raster_r = np.full((height, width), np.nan, dtype=np.float32)
        raster_g = np.full((height, width), np.nan, dtype=np.float32)
        raster_b = np.full((height, width), np.nan, dtype=np.float32)
        raster_z = np.full((height, width), np.nan, dtype=np.float32) if include_height else None

        rows = highest_points_pd["row"].to_numpy(dtype=int)
        cols = highest_points_pd["col"].to_numpy(dtype=int)

        raster_r[rows, cols] = highest_points_pd["r"]
        raster_g[rows, cols] = highest_points_pd["g"]
        raster_b[rows, cols] = highest_points_pd["b"]
        if include_height and raster_z is not None:
            raster_z[rows, cols] = highest_points_pd["z"]
        print("Rasters filled.")

        # --- (Optional) Interpolate or Calculate VIs ---
        veg_indices = {}
        if include_vi:
            print("Calculating vegetation indices...")
            veg_indices = LasToFileCreator.calculate_vegetation_indices(raster_r, raster_g, raster_b)
            print("VI calculated.")

        # --- 6. Write to GeoTIFF ---
        os.makedirs(os.path.dirname(output_tiff_path), exist_ok=True)
        band_count = 3 + (1 if include_height else 0) + len(veg_indices)
        output_dtype = rasterio.float32

        with rasterio.open(
                output_tiff_path, 'w', driver='GTiff',
                height=height, width=width, count=band_count,
                dtype=output_dtype, crs=crs, transform=transform,
                nodata=np.nan
        ) as dst:
            dst.write(raster_r, 1)
            dst.set_band_description(1, 'Red')
            dst.write(raster_g, 2)
            dst.set_band_description(2, 'Green')
            dst.write(raster_b, 3)
            dst.set_band_description(3, 'Blue')

            band_idx = 4
            if include_height and raster_z is not None:
                dst.write(raster_z, band_idx)
                dst.set_band_description(band_idx, 'Height (max Z)')
                band_idx += 1
            if include_vi:
                for name, vi_array in veg_indices.items():
                    dst.write(vi_array, band_idx)
                    dst.set_band_description(band_idx, f'{name} vegetation index')
                    band_idx += 1

        print(f"✅ Saved {band_count}-band GeoTIFF to {output_tiff_path}")









