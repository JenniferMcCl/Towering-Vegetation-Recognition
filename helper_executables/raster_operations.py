# This is to pre- or post-process functions on raster data.

from ld_modules.geotiff_conversion import GeoTiffConversion

NODATA_VALUE = -32768
input_dir = "folder with raster without set no data value"
output_dir = "folder for raster with set no data value"
folder = "/data/mcclelland/processed/db_data/data/all_bands_r/"

if __name__ == "__main__":
    # This creates a png for each raster by the rgb values.
    GeoTiffConversion.rasters_to_png(folder)

    # This sets the given nan to all raster.
    GeoTiffConversion.update_nans(input_dir, output_dir, NODATA_VALUE)
