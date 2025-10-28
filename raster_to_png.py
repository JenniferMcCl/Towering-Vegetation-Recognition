
from ld_modules.geotiff_conversion import GeoTiffConversion

import rasterio
import numpy as np
from pathlib import Path

def update_nans():

    input_dir = Path("/data/mcclelland/processed/dl_metrics/rgb_no_nan/")
    output_dir = Path("/data/mcclelland/processed/dl_metrics/rgb/")
    output_dir.mkdir(exist_ok=True)

    CUSTOM_NODATA = -32768  # your desired value

    for tif in input_dir.glob("*.tif"):
        with rasterio.open(tif) as src:
            profile = src.profile
            data = src.read()  # (bands, H, W), preserves np.nan if present

        # replace nan with your custom value
        data = np.nan_to_num(data, nan=CUSTOM_NODATA)

        # set metadata nodata
        profile.update(nodata=CUSTOM_NODATA)

        # write back
        out = output_dir / tif.name
        with rasterio.open(out, "w", **profile) as dst:
            dst.write(data)

print("Done.")


if __name__ == "__main__":
    folder = "/data/mcclelland/processed/db_data/data/all_bands_r/"  # change this
    #GeoTiffConversion.rasters_to_png(folder)
    update_nans()
