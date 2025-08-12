import os
import time
import laspy

import numpy as np
import pandas as pd

import rasterio
from rasterio.transform import from_origin

# For multithreaded interpolation
import torch
import torch.nn.functional as F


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
        x_shifted = x - x.min()
        y_shifted = y - y.min()
        pixel_size = 1.0 * down_scale_factor if downscale else 1.0

        width = np.ceil(x_shifted.max() / pixel_size).astype(int)
        height = np.ceil(y_shifted.max() / pixel_size).astype(int)

        print(f"Output image: {width} x {height} pixels")

        col = (x_shifted / pixel_size).astype(int)
        row = height - (y_shifted / pixel_size).astype(int) - 1

        # Step 4: Raster initialization
        raster_r = np.full((height, width), np.nan, dtype=np.float32)
        raster_g = np.full((height, width), np.nan, dtype=np.float32)
        raster_b = np.full((height, width), np.nan, dtype=np.float32)
        raster_z = np.full((height, width), np.nan, dtype=np.float32) if include_height else None
        raster_class = np.full((height, width), np.nan, dtype=np.int8)
        raster_r[row, col], raster_g[row, col], raster_b[row, col] = red, green, blue
        raster_class[row, col] = classification
        if include_height:
            raster_z[row, col] = z

        print(f"Initial rasters created ({time.time() - start:.2f}s)")

        veg_classes = {3, 4, 5}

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
            "z": [GeoTiffCreator.extract_scalar_z(val) for val in z]
        })
        pdf = pdf.dropna(subset=["z"])
        df_max = pdf.sort_values("z").drop_duplicates(subset=["row", "col"], keep="last")
        pdf_veg = pdf[pdf["class"].isin(veg_classes)]
        pdf_nonveg = pdf[~pdf["class"].isin(veg_classes)]

        # --- Take tallest vegetation per pixel ---
        df_veg_max = pdf_veg.drop_duplicates(subset=["row", "col"], keep="last")

        # --- For pixels with no vegetation, take tallest overall ---
        pixels_with_veg = set(zip(df_veg_max["row"], df_veg_max["col"]))
        df_nonveg_max = (
            pdf_nonveg[~pdf_nonveg[["row", "col"]].apply(tuple, axis=1).isin(pixels_with_veg)]
            .drop_duplicates(subset=["row", "col"], keep="last")
        )

        # --- Combine vegetation-preferred and fallback ---
        df_max_veg = pd.concat([df_veg_max, df_nonveg_max], ignore_index=True)

        raster_r[df_max["row"].astype(int), df_max["col"].astype(int)] = df_max["r"]
        raster_g[df_max["row"].astype(int), df_max["col"].astype(int)] = df_max["g"]
        raster_b[df_max["row"].astype(int), df_max["col"].astype(int)] = df_max["b"]
        raster_class[df_max["row"].astype(int), df_max["col"].astype(int)] = df_max_veg["class"]
        if include_height:
            raster_z[df_max["row"].astype(int), df_max["col"].astype(int)] = df_max["z"]
        print(f"Rasters filled using max Z per pixel ({time.time() - start:.2f}s)")

        # Step 7: Calculate vegetation indices
        vi_bands = {}
        if include_vi:
            vi_bands = GeoTiffCreator.calculate_vegetation_indices(raster_r, raster_g, raster_b)
            print(f"Vegetation indices calculated ({time.time() - start:.2f}s)")

        # Step 8: Interpolate NaNs
        if interpolate:
            raster_r = GeoTiffCreator.interpolate_nans_pytorch(raster_r, np.nan)
            raster_g = GeoTiffCreator.interpolate_nans_pytorch(raster_g, np.nan)
            raster_b = GeoTiffCreator.interpolate_nans_pytorch(raster_b, np.nan)
            if include_height:
                raster_z = GeoTiffCreator.interpolate_nans_pytorch(raster_z, np.nan)
            print(f" Interpolation completed ({time.time() - start:.2f}s)")

        if mask_veg:
            # Step 9: Mask out invalid areas
            raster_r[invalid_mask] = rgb_nan
            raster_g[invalid_mask] = rgb_nan
            raster_b[invalid_mask] = rgb_nan
            if include_height:
                raster_z[invalid_mask] = rgb_nan

        raster_r[np.nan] = rgb_nan
        raster_g[np.nan] = rgb_nan
        raster_b[np.nan] = rgb_nan

        if include_height:
            raster_z[np.nan] = rgb_nan

        # Step 10: Write to GeoTIFF
        os.makedirs(os.path.dirname(output_tiff_path), exist_ok=True)
        band_count = 4 + int(include_height) + len(vi_bands)
        band_dtype = rasterio.float32
        transform = from_origin(x.min(), y.min() + pixel_size * height, pixel_size, pixel_size)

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

            dst.write(raster_class.astype(rasterio.uint8), idx)
            dst.update_tags(idx, description='Classification')
            idx += 1

            for name, band in vi_bands.items():
                dst.write(band.astype(rasterio.float32), idx)
                dst.update_tags(idx, description=name)
                idx += 1

        print(f"GeoTIFF saved: {output_tiff_path} ({time.time() - start:.2f}s)")

    @staticmethod
    def extract_scalar_z(val):
        if isinstance(val, (np.ndarray, list, laspy.point.dims.ScaledArrayView)):
            return float(val[0]) if len(val) > 0 else np.nan
        return float(val)

    @staticmethod
    def interpolate_nans_pytorch(arr_np, rgb_nan):
        # Step 1: Make a copy and ensure all invalids (0 or nan) are treated as missing
        arr = np.copy(arr_np)

        # Mask for valid data: values not nan and not 0
        mask = (~np.isnan(arr))

        print(f"Input shape: {arr.shape}")
        print(f"Valid data points: {np.count_nonzero(mask)} / {arr.size}")

        if np.count_nonzero(mask) < 3:
            print("Not enough data to interpolate. Skipping.")
            return arr_np  # return original if too little data

        # Replace invalids (NaN or 0) with NaN for interpolation
        arr[~mask] = rgb_nan

        H, W = arr.shape
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Convert to tensors
        arr_tensor = torch.tensor(arr, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)
        weight_mask = torch.tensor(mask.astype(np.float32), device=device).unsqueeze(0).unsqueeze(0)

        # Create interpolation grid
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, H, device=device),
            torch.linspace(-1, 1, W, device=device),
            indexing='ij'
        )
        grid = torch.stack((xx, yy), dim=-1).unsqueeze(0)

        # Interpolate
        interp = F.grid_sample(arr_tensor * weight_mask, grid, mode='bilinear', padding_mode='zeros',
                               align_corners=True)

        interp_weights = F.grid_sample(weight_mask, grid, mode='bilinear', padding_mode='zeros', align_corners=True)

        # Avoid division by zero
        interp_weights[interp_weights == 0] = 1.0
        result = (interp / interp_weights).squeeze().cpu().numpy()

        print(f"Interpolation complete. Remaining NaNs: {np.isnan(result).sum()}")
        return result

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

    @staticmethod
    def convert_grayscale_float_to_int(tiff_path, tiff_path_out, method='round', dtype='int16'):
        """
        Converts a grayscale float GeoTIFF to integer and writes to a new file.

        Parameters:
            tiff_path (str): Input GeoTIFF file.
            tiff_path_out (str): Output GeoTIFF file.
            method (str): 'round', 'floor', or 'ceil'.
            dtype (str): 'int8', 'int16', or 'int32'.
        """
        with rasterio.open(tiff_path) as src:
            data = src.read(1)
            nan_count = np.sum(data == 0)
            print(nan_count)

            if method == 'round':
                int_data = np.round(data)
            elif method == 'floor':
                int_data = np.floor(data)
            elif method == 'ceil':
                int_data = np.ceil(data)
            else:
                raise ValueError("Method must be 'round', 'floor', or 'ceil'")

            int_data = int_data.astype(dtype)

            # Copy and update metadata
            meta = src.meta.copy()
            meta.update({
                'dtype': dtype,
                'nodata': 0,
                'count': 1,
                'compress': 'lzw'
            })

            with rasterio.open(tiff_path_out, 'w', **meta) as dst:
                dst.write(int_data, 1)

            print(f"Saved int {dtype} GeoTIFF to: {tiff_path_out}")
