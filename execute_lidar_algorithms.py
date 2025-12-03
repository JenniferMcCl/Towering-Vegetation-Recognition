#--------------------------------------------------------------------------------------------------------------------------------
# Name:        execute_selected_algorithms
# Purpose:
#
# Author:      jennifer.mcclelland
#
# Created:     2025
# Copyright:   (c) jennifer.mcclelland 2025
#
# This is used to test and display. Cluster all by class is not extended to DB creation yet (TODO)
# The main execution is done in the CreateAgriRefDatabase repository create_lidar_grid_monitoring.py.
#
#--------------------------------------------------------------------------------------------------------------------------------

import os

from helper_executables.raster_operations import NODATA_VALUE
from ld_modules.las_to_file_creator import LasToFileCreator
from ld_modules.geotiff_creator import GeoTiffCreator
from ld_modules.plant_cluster_detector import PlantClusterDetector
from ld_modules.plant_detector import PlantDetector

NODATA_VALUE = -32768
DOWNSCALE_FACTOR = 0.2

def main():

    # This is to create vector data of each tile via the pre-classification. Important. Can be added to database creation. (TODO)
    base_folder = "/data/mcclelland/processed/db_data/"
    input_laz_folder = os.path.join(base_folder, "data/norm/")
    output_folder = "/data/mcclelland/processed/dl_metrics/classified_polys/"
    PlantClusterDetector.cluster_all_by_class(input_laz_folder, output_folder, parallel=True)

    # These are paths to example data and example usages to test implemented algorithms.
    lidar_folder = "/home/mcclelland/application_data/digi_z_lidar/"
    cropped_folder = "/home/mcclelland/application_data/crop_output/"
    experim_output_folder = "/home/mcclelland/application_data/experim_output/"

    input_lidar = lidar_folder + "1km_538_5930.las"
    path_crop = cropped_folder + "1km_538_5930_cropped.las"
    path_crop_2 = cropped_folder + "1km_537_5930_cropped.las"
    path_crop_n = cropped_folder + "1km_538_5930_crop_n.las"
    path_crop_2_n = cropped_folder + "1km_537_5930_crop_n.las"

    path_crop_dem = experim_output_folder + "1km_538_5930_dem.tiff"
    path_crop_chm = experim_output_folder + "1km_538_5930_chm.tiff"
    path_crop_chm_p = experim_output_folder + "1km_538_5930_chm.png"
    path_crop_dem_p = experim_output_folder + "1km_538_5930_dem.png"
    path_crop_chm_max = experim_output_folder + "1km_538_5930_tree_top_max.geojson"
    path_crop_chm_watershed = experim_output_folder + "1km_538_5930_tree_top_watershed.geojson"

    LasToFileCreator.create_norm_las_and_interp_dem_img(path_crop, path_crop_n, path_crop_dem, path_crop_dem_p, DOWNSCALE_FACTOR, 5000)

    path_crop_chm = experim_output_folder + "1km_542_5929_chm.tiff"
    path_crop_chm_veg = experim_output_folder + "1km_542_5929_chm_veg.tiff"
    path_crop_chm_p = experim_output_folder + "1km_542_5929_chm_p.png"
    path_crop_chm_max = experim_output_folder + "1km_542_5929_tree_top_max.geojson"
    path_crop_chm_watershed = experim_output_folder + "1km_542_5929_tree_top_watershed.geojson"

    detector = PlantDetector(
        resolution=0.5,
        downscale=True,
        min_tree_height=2.0,
        max_tree_height=20.0,
        rgb_nan = NODATA_VALUE)

    detector.las_to_chm_from_normalized(path_crop, path_crop_chm, path_crop_chm_p, path_crop_chm_veg)
    chm, transform = detector.load_chm(path_crop_chm, nodata_value=NODATA_VALUE)

    detector.detect_tree_top_by_max(chm, transform, path_crop_chm_max, 2.0)
    detector.detect_tree_tops_by_watershed(chm, 2, detector.min_tree_height, path_crop_chm_watershed, transform)

    GeoTiffCreator.las_to_geotiff(path_crop, experim_output_folder + "1km_538_5930_crop_interp_all_classes.tiff",
                                  downscale = True,
                                  down_scale_factor = DOWNSCALE_FACTOR,
                                  include_height = True,
                                  include_class=True,
                                  include_vi = True,
                                  interpolate = True,
                                  mask_veg = False,
                                  rgb_nan = NODATA_VALUE)

    print("Success!")

if __name__ == "__main__":
    main()







