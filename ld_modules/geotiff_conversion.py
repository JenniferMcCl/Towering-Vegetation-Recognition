#--------------------------------------------------------------------------------------------------------------------------------
# Name:        geotiff_conversion
# Purpose:
#
# Author:      jennifer.mcclelland
#
# Created:     2025
# Copyright:   (c) jennifer.mcclelland 2025
#
#--------------------------------------------------------------------------------------------------------------------------------


import os
import rasterio
from pathlib import Path

import numpy as np

from PIL import Image


class GeoTiffConversion:

    @staticmethod
    def raster_to_png(input_path):
        if os.path.exists(input_path.with_suffix(".png")):
            return

        with rasterio.open(input_path) as src:
            # Read RGB bands (assuming 1=R, 2=G, 3=B)
            r = src.read(1)
            g = src.read(2)
            b = src.read(3)

            # Normalize to 0–255 if necessary
            def normalize_band(band):
                if band.max() <= 255:
                    return band.astype(np.uint8)
                return ((band - band.min()) / (band.max() - band.min()) * 255).astype(np.uint8)

            r, g, b = map(normalize_band, (r, g, b))

            # Stack into RGB image
            rgb = np.dstack((r, g, b))

            # Save as PNG
            out_file = input_path.with_suffix(".png")
            Image.fromarray(rgb).save(out_file)

        print(f"Saved: {out_file}")

    @staticmethod
    def rasters_to_png(input_folder):
        input_folder = Path(input_folder)

        for raster_file in input_folder.glob("*.tiff"):
            GeoTiffConversion.raster_to_png(raster_file)

    @staticmethod
    def update_nans(input_path, output_path, nodata_value):

        input_path = Path(input_path)
        output_path = Path(output_path)

        output_path.mkdir(exist_ok=True)

        for tif in input_path.glob("*.tif"):
            with rasterio.open(tif) as src:
                profile = src.profile.copy()  # important: copy, do NOT mutate original
                bands = src.read()  # (bands, H, W)
                descriptions = list(src.descriptions)  # preserve band names

            # replace NaN values only
            bands = np.nan_to_num(bands, nan=nodata_value)

            # only update nodata — nothing else altered
            profile.update(nodata=nodata_value)

            out = output_path / tif.name
            with rasterio.open(out, "w", **profile) as dst:
                dst.write(bands)
                # restore original band descriptions explicitly
                if descriptions:
                    dst.descriptions = descriptions

        print("Done.")

