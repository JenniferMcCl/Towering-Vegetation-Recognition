#--------------------------------------------------------------------------------------------------------------------------------
# Name:        execute_selected_algorithms
# Purpose:
#
# Author:      jennifer.mcclelland
#
# Created:     2025
# Copyright:   (c) jennifer.mcclelland 2025
#
#--------------------------------------------------------------------------------------------------------------------------------

import argparse
from ld_modules.las_to_file_creator import LasToFileCreator
from ld_modules.geotiff_creator import GeoTiffCreator
from ld_modules.plant_cluster_detector import PlantClusterDetector
from ld_modules.tree_detector import TreeDetector


def main():
    parser = argparse.ArgumentParser()

    lidar_folder_fuubio = "/home/mcclelland/application_data/project_external/lidar_fuubio/"
    experim_output_folder = "/home/mcclelland/application_data/project_external/results_fuubio/"
    cropped_output = "/home/mcclelland/application_data/project_external/results_fuubio/cropped/"

    path_tile = lidar_folder_fuubio + "1km_556_5929.laz"
    path_cropped =cropped_output + "1km_555_5929_crop.laz"
    path_cropped_n = experim_output_folder + "1km_555_5929_crop_n.laz"
    path_cropped_dem_p = experim_output_folder + "1km_555_5929_crop_dem.png"
    path_cropped_dem = experim_output_folder + "1km_555_5929_crop_dem.tiff"
    path_cropped_chm = experim_output_folder + "1km_555_5929_crop_chm_0.2r_cog.tiff"
    path_cropped_chm_p = experim_output_folder + "1km_555_5929_crop_chm.png"

    path_tile = "/home/mcclelland/application_data/project_external/lidar_fuubio/saskia_renamed/saskia_area.laz"

    #LasToFileCreator.create_normalized_las_and_dem_img(path_cropped, path_cropped_n, path_cropped_dem_p)

    LasToFileCreator.create_raster_dem_from_ground(path_cropped, path_cropped_dem)

    TreeDetector(
        resolution=0.2,
        downscale=True,
        min_tree_height=0.5,
        max_tree_height=20.0,
        rgb_nan = -32768).las_to_chm(path_cropped, path_cropped_chm, path_cropped_chm_p)

    GeoTiffCreator.las_to_geotiff(path_tile, experim_output_folder + "saskia_area_VI_0.2r_interp_all_classes.tiff",
        downscale = True,
        down_scale_factor = 0.2,
        include_height = True,
        include_class=True,
        include_vi = True,
        interpolate = True,
        mask_veg = False,
        rgb_nan = -32768)

    print("Success!")



if __name__ == "__main__":
    main()




