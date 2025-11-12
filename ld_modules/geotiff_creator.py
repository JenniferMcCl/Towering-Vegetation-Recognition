#--------------------------------------------------------------------------------------------------------------------------------
# Name:        geotiff_creator
# Purpose:
#
# Author:      jennifer.mcclelland
#
# Created:     2025
# Copyright:   (c) jennifer.mcclelland 2025
#
#--------------------------------------------------------------------------------------------------------------------------------

import os
import time
import laspy
import glob

import numpy as np
import pandas as pd
from scipy.ndimage import binary_closing

import rasterio
from rasterio import features
import geopandas as gpd
import io
import psycopg2

from ld_modules.las_to_file_creator import LasToFileCreator

class GeoTiffCreator:
    """
    A utility class for converting LAS point clouds to GeoTIFF raster images
    using RGB and height data with optional interpolation and vegetation index computation.
    """

    @staticmethod
    def las_to_geotiff(
        las_path: str,
        output_tiff_path: str,
        downscale: bool = True,
        down_scale_factor: float = 0.5,
        include_height: bool = True,
        include_vi: bool = True,
        include_class: bool = True,
        interpolate: bool = True,
        mask_veg:bool = False,
        rgb_nan:int=-32768
    ):
        """
        Main method to convert a LAS file to a multi-band GeoTIFF image.
        """

        start = time.time()
        print("Starting LAS to GeoTIFF conversion")

        # Step 1: Read LAS
        las = laspy.read(las_path)
        x, y, z = las.x, las.y, las.z
        points = np.vstack((las.x, las.y, las.z)).T
        classification = las.classification
        red, green, blue = las.red.astype(np.float32), las.green.astype(np.float32), las.blue.astype(np.float32)
        print(f"LAS file read ({time.time() - start:.2f}s)")
        print(f"Amount points read: {len(points)}")

        # Step 2: Normalize RGB if needed
        if red.max() > 255:
            red = (red / 65535.0) * 255
            green = (green / 65535.0) * 255
            blue = (blue / 65535.0) * 255

        # Step 3: Coordinate shifting & grid definition
        width, height, col, row, x_shifted, y_shifted, transform = LasToFileCreator.get_raster_and_shifted(x, y, down_scale_factor, downscale)

        # Step 4: Raster initialization
        raster_r = np.full((height, width), np.nan, dtype=np.float32)
        raster_g = np.full((height, width), np.nan, dtype=np.float32)
        raster_b = np.full((height, width), np.nan, dtype=np.float32)
        raster_z = np.full((height, width), np.nan, dtype=np.float32) if include_height else None
        raster_class = np.full((height, width), np.nan, dtype=np.int8) if include_class else None

        raster_r[row, col], raster_g[row, col], raster_b[row, col] = red, green, blue

        if include_height:
            z = GeoTiffCreator.extract_scalar_z_array(z)
            raster_z[row, col] = z

        if include_class:
            classification = GeoTiffCreator.extract_scalar_class_array(classification)
            raster_class[row, col] = classification

        print(f"Initial rasters created ({time.time() - start:.2f}s)")

        veg_classes = {3, 4, 5}

        invalid_mask = None
        if mask_veg:
            # Step 5: Create classification mask
            class_array = np.full((height, width), np.nan, dtype=np.float32)
            class_array[row, col] = classification
            valid_mask = np.isin(class_array, list(veg_classes))
            invalid_mask = ~valid_mask

        # Step 6: Raster aggregation via Pandas (keep highest Z per pixel)
        pdf = pd.DataFrame({
            "row": row,
            "col": col,
            "r": red,
            "g": green,
            "b": blue,
            "class": classification,
            "z": z
        })

        pdf = pdf.dropna(subset=["z"])
        z_max = pdf.sort_values("z").drop_duplicates(subset=["row", "col"], keep="last")

        raster_r[z_max["row"].astype(int), z_max["col"].astype(int)] = z_max["r"]
        raster_g[z_max["row"].astype(int), z_max["col"].astype(int)] = z_max["g"]
        raster_b[z_max["row"].astype(int), z_max["col"].astype(int)] = z_max["b"]

        if include_height:
            raster_z[z_max["row"].astype(int), z_max["col"].astype(int)] = z_max["z"]
            print(f"Rasters filled using max Z per pixel ({time.time() - start:.2f}s)")

        if include_class:
            #df_max_veg = GeoTiffCreator.extract_veg_or_general_max(pdf, veg_classes)
            #raster_class[z_max["row"].astype(int), z_max["col"].astype(int)] = df_max_veg["class"]
            class_max = pdf.sort_values("class").drop_duplicates(subset=["row", "col"], keep="last")
            raster_class[class_max["row"].astype(int), class_max["col"].astype(int)] = class_max["class"]
            print(f"Max Vegetation or general class calculated ({time.time() - start:.2f}s)")

        vi_bands = {}
        if include_vi:
            vi_bands = GeoTiffCreator.calculate_vegetation_indices(raster_r, raster_g, raster_b)
            print(f"Vegetation indices calculated ({time.time() - start:.2f}s)")

        if interpolate:
            raster_r = LasToFileCreator.interpolate_nans_ground_values(raster_r)
            raster_g = LasToFileCreator.interpolate_nans_ground_values(raster_g)
            raster_b = LasToFileCreator.interpolate_nans_ground_values(raster_b)
            if include_height:
                raster_z = LasToFileCreator.interpolate_nans_ground_values(raster_z)
            print(f" Interpolation completed ({time.time() - start:.2f}s)")

        raster_r[np.isnan(raster_r)] = rgb_nan
        raster_g[np.isnan(raster_g)] = rgb_nan
        raster_b[np.isnan(raster_b)] = rgb_nan
        if include_height:
            raster_z[np.isnan(raster_z)] = rgb_nan

        if mask_veg and invalid_mask is not None:
            raster_r[invalid_mask] = rgb_nan
            raster_g[invalid_mask] = rgb_nan
            raster_b[invalid_mask] = rgb_nan
            if include_height:
                raster_z[invalid_mask] = rgb_nan

        # Step 10: Write to GeoTIFF
        os.makedirs(os.path.dirname(output_tiff_path), exist_ok=True)
        band_count = 3 + int(include_height) + int(include_class) + len(vi_bands)
        band_dtype = rasterio.float32

        # Write to path
        with rasterio.open(
            output_tiff_path,
            'w',
            driver='GTiff',
            height=height,
            width=width,
            count=band_count,
            dtype=band_dtype,
            crs='EPSG:25832',
            transform=transform,
            nodata=rgb_nan
        ) as dst:
            dst.write(np.clip(raster_r, 0, 255).astype(rasterio.float32), 1)
            dst.update_tags(1, description='Red')
            dst.write(np.clip(raster_g, 0, 255).astype(rasterio.float32), 2)
            dst.update_tags(2, description='Green')
            dst.write(np.clip(raster_b, 0, 255).astype(rasterio.float32), 3)
            dst.update_tags(3, description='Blue')

            idx = 4
            if include_height:
                dst.write(raster_z.astype(rasterio.float32), idx)
                dst.update_tags(idx, description='Height (max Z)')
                idx += 1

            if include_class:
                dst.write(raster_class.astype(rasterio.uint8), idx)
                dst.update_tags(idx, description='Classification')
                idx += 1

            for name, band in vi_bands.items():
                dst.write(band.astype(rasterio.float32), idx)
                dst.update_tags(idx, description=name)
                idx += 1

        print(f"GeoTIFF saved: {output_tiff_path} ({time.time() - start:.2f}s)")

    @staticmethod
    def annotated_geojsons_to_geotiffs(
            geojson_folder: str,
            mask_folder: str,
            output_folder: str,
            nodata_value: float = -9999.0,
            debug: bool = False
    ):
        """
        Rasterizes polygons from GeoJSON files to GeoTIFFs using the resolution and georeferencing
        of corresponding mask files. Each pixel value encodes <macroclass_id>.<class_id>.

        Parameters
        ----------
        geojson_folder : str
            Folder containing input GeoJSON polygon files.
        mask_folder : str
            Folder containing reference GeoTIFF mask files (same naming pattern).
        output_folder : str
            Output folder where GeoTIFFs will be written.
        nodata_value : float, optional
            Value assigned to pixels without polygons (default: -9999.0).
        debug : bool, optional
            If True, prints progress and debug info.
        """

        os.makedirs(output_folder, exist_ok=True)
        #geojson_files = glob.glob(os.path.join(geojson_folder, "*.geojson")) + \
        #                glob.glob(os.path.join(geojson_folder, "*.json"))

        geojson_files = glob.glob(os.path.join(geojson_folder, "*.gpkg"))

        for geojson_path in geojson_files:
            name = os.path.splitext(os.path.basename(geojson_path))[0].replace("_cl", "")
            out_path = os.path.join(output_folder, f"{name}_annot.tif")

            if os.path.exists(out_path):
                continue

            # Match mask file by name substring
            mask_candidates = glob.glob(os.path.join(mask_folder, f"*{name}*.tif"))
            if not mask_candidates:
                if debug:
                    print(f"No matching mask found for {name}")
                continue

            mask_path = mask_candidates[0]
            if debug:
                print(f"Processing {name} with mask {os.path.basename(mask_path)}")

            try:
                # Read mask to get transform, shape, crs
                with rasterio.open(mask_path) as src:
                    meta = src.meta.copy()
                    transform = src.transform
                    shape = (src.height, src.width)
                    crs = src.crs
            except Exception as e:
                print(f"Failed to read mask {mask_path}: {e}")
                continue

            try:
                gdf = gpd.read_file(geojson_path)
            except Exception as e:
                print(f"Failed to read geojson {geojson_path}: {e}")
                continue

            # Ensure geometry + required columns exist
            if gdf.empty or "macroclass_id" not in gdf.columns or "class_id" not in gdf.columns:
                if debug:
                    print(f" Skipping {name}: missing required fields or empty file.")
                continue

            # Drop missing or invalid geometries and fix topology
            gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notnull()].copy()
            gdf["geometry"] = gdf.geometry.buffer(0)

            # Drop any rows that became empty or invalid after buffering
            gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notnull()]
            if gdf.empty:
                if debug:
                    print(f"All polygons in {geojson_path} were empty or invalid after cleaning.")
                continue

            # Calculate numeric raster value as float: macro.class
            gdf["value"] = gdf["macroclass_id"].astype(str) + "." + gdf["class_id"].astype(str)
            gdf["value"] = gdf["value"].astype(float)

            shapes = [(geom, val) for geom, val in zip(gdf.geometry, gdf["value"])]

            # Rasterize
            raster = features.rasterize(
                shapes=shapes,
                out_shape=shape,
                transform=transform,
                fill=nodata_value,
                dtype="float32",
            )

            # Update metadata
            meta.update({
                "count": 1,
                "dtype": "float32",
                "nodata": nodata_value,
                "compress": "lzw",
            })

            # Save raster
            out_path = os.path.join(output_folder, f"{name}_annot.tif")
            with rasterio.open(out_path, "w", **meta) as dst:
                dst.write(raster, 1)

            if debug:
                print(f"Wrote {out_path}")

        if debug:
            print("All GeoJSONs processed.")

    @staticmethod
    def las_to_class_mask_geotiff(las_path: str, output_tiff_path: str,
                                  downscale: bool = True, down_scale_factor: float = 1.0,
                                  classes: list[int] = None,
                                  fill_holes: bool = True,
                                  hole_size: int = 3):
        """
        Creates a binary class occupancy mask GeoTIFF from a LAS file.

        Parameters:
            las_path (str): Input LAS file path.
            output_tiff_path (str): Output GeoTIFF path.
            downscale (bool): Whether to downscale coordinates.
            down_scale_factor (float): Scaling factor.
            classes (list[int]): List of class IDs to include in mask.
            fill_holes (bool): Whether to fill small gaps in valid regions.
            hole_size (int): Size of structuring element for hole filling.
        """
        las = laspy.read(las_path)
        x, y = las.x, las.y
        las_classes = las.classification

        if classes is None or len(classes) == 0:
            raise ValueError("Must provide at least one class ID in 'classes' parameter")

        # Boolean mask of points belonging to requested classes
        point_mask = np.isin(las_classes, classes)

        # Use your existing method for rasterization / pixel index calculation
        width, height, col, row, _, _, transform = LasToFileCreator.get_raster_and_shifted(
            x, y, down_scale_factor, downscale
        )

        # Initialize empty mask raster
        mask_raster = np.zeros((height, width), dtype=np.uint8)

        # Assign 1 to pixels touched by any point of the requested classes
        mask_raster[row[point_mask], col[point_mask]] = 1

        # Optional: fill small holes inside valid areas
        if fill_holes:
            struct_elem = np.ones((hole_size, hole_size), dtype=bool)
            mask_raster = binary_closing(mask_raster, structure=struct_elem).astype(np.uint8)

        # Save as GeoTIFF
        os.makedirs(os.path.dirname(output_tiff_path), exist_ok=True)
        with rasterio.open(
                output_tiff_path,
                'w',
                driver='GTiff',
                height=height,
                width=width,
                count=1,
                dtype=rasterio.uint8,
                transform=transform,
                crs='EPSG:25832'
        ) as dst:
            dst.write(mask_raster, 1)
            dst.update_tags(1, description=f'Binary mask for classes: {classes}')

        print(f"Saved class mask GeoTIFF to {output_tiff_path}")
        return mask_raster, transform

    @staticmethod
    def extract_scalar_z_array(z_array):
        # z_array is a ScaledArrayView; take first element directly
        return np.asarray(z_array).astype(float)

    @staticmethod
    def extract_scalar_class_array(class_array):
        # class_array is a SubFieldView; take first element directly
        return np.asarray(class_array).astype(int)

    @staticmethod
    def extract_veg_or_general_max(pdf, veg_classes):
        # Group by pixel location
        def choose_class(group):
            veg = group[group["class"].isin(veg_classes)]
            if not veg.empty:
                return veg.loc[veg["z"].idxmax()]  # tallest vegetation
            else:
                return group.loc[group["z"].idxmax()]  # tallest overall

        return pdf.groupby(["row", "col"], group_keys=False).apply(choose_class)

    @staticmethod
    def calculate_vegetation_indices(r, g, b):
        epsilon = 1e-10
        indices = {
            "VDVI": (2 * g - r - b) / (2 * g + r + b + epsilon),
            "NGRDI": (g - r) / (g + r + epsilon),
            "VARI": (g - r) / (g + r - b + epsilon),
            "GRRI": g / (r + epsilon),
            "VEG": g / ((r ** 0.667) * (b ** (1 - 0.667)) + epsilon),
            "MGRVI": (g ** 2 - r ** 2) / (g ** 2 + r ** 2 + epsilon)
        }
        return indices
