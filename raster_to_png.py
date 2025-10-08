
from ld_modules.geotiff_conversion import GeoTiffConversion

if __name__ == "__main__":
    folder = "/data/mcclelland/db_data/data/all_bands_r/"  # change this
    GeoTiffConversion.rasters_to_png(folder)
