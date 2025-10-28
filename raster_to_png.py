
from ld_modules.geotiff_conversion import GeoTiffConversion

import rasterio
import numpy as np
from pathlib import Path

def update_nans():

    input_dir = Path("/data/mcclelland/processed/dl_metrics/pc_no_nan/")
    output_dir = Path("/data/mcclelland/processed/dl_metrics/rgb/")
    output_dir.mkdir(exist_ok=True)

    CUSTOM_NODATA = -32768  # your desired value

    for tif in input_dir.glob("*.tif"):
        with rasterio.open(tif) as src:
            profile = src.profile.copy()  # important: copy, do NOT mutate original
            bands = src.read()  # (bands, H, W)
            descriptions = list(src.descriptions)  # preserve band names

        # replace NaN values only
        bands = np.nan_to_num(bands, nan=CUSTOM_NODATA)

        # only update nodata — nothing else altered
        profile.update(nodata=CUSTOM_NODATA)

        out = output_dir / tif.name
        with rasterio.open(out, "w", **profile) as dst:
            dst.write(bands)
            # restore original band descriptions explicitly
            if descriptions:
                dst.descriptions = descriptions

    print("Done.")



if __name__ == "__main__":
    folder = "/data/mcclelland/processed/db_data/data/all_bands_r/"  # change this
    #GeoTiffConversion.rasters_to_png(folder)
    update_nans()
