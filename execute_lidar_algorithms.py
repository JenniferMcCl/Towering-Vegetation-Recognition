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
import os

def main():
    parser = argparse.ArgumentParser()

    lidar_folder_fuubio = "/home/mcclelland/application_data/project_external/lidar_fuubio/"
    experim_output_folder = "/home/mcclelland/application_data/project_external/results_fuubio/"
    cropped_output = "/home/mcclelland/application_data/project_external/results_fuubio/"

    path_tile = lidar_folder_fuubio + "1km_556_5929.laz"
    path_cropped =cropped_output + "1km_555_5929_crop_n.laz"
    path_cropped_n = experim_output_folder + "1km_555_5929_crop_n.laz"
    path_cropped_dem_p = experim_output_folder + "1km_555_5929_crop_dem.png"
    path_cropped_dem = experim_output_folder + "1km_555_5929_crop_dem.tiff"
    path_cropped_chm = experim_output_folder + "1km_555_5929_crop_chm_0.2r_cog.tiff"
    path_cropped_chm_p = experim_output_folder + "1km_555_5929_crop_chm.png"

    path_tile = "/home/mcclelland/application_data/project_external/lidar_fuubio/saskia_renamed/saskia_area.laz"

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

    #LasToFileCreator.create_norm_las_and_interp_dem_img(path_crop, path_crop_n, path_crop_dem_p, showplot=True)

    #LasToFileCreator.create_interp_r_dem_from_ground(path_crop, path_crop_dem)

    input_lidar = "/data/mcclelland/digi_z_original_2/1km_542_5929.laz"
    path_crop_chm = experim_output_folder + "1km_542_5929_chm.tiff"
    path_crop_chm_p = experim_output_folder + "1km_542_5929_chm_p.png"
    path_crop_chm_max = experim_output_folder + "1km_542_5929_tree_top_max.geojson"
    path_crop_chm_watershed = experim_output_folder + "1km_542_5929_tree_top_watershed.geojson"

    detector = TreeDetector(
        resolution=0.5,
        downscale=True,
        min_tree_height=2.0,
        max_tree_height=20.0,
        rgb_nan = -32768)

    #chm, transform, b = detector.las_to_interp_chm(path_crop, path_crop_chm, path_crop_chm_p)

    chm, transform = detector.load_chm(path_crop_chm, nodata_value=-32768, min_tree_height=2.0)

    #detector.detect_tree_top_by_max(chm, transform, path_crop_chm_max)
    detector.detect_tree_tops_by_watershed(chm, 2, detector.min_tree_height, path_crop_chm_watershed, transform)

    GeoTiffCreator.las_to_geotiff(path_crop, experim_output_folder + "saskia_area_VI_0.2r_interp_all_classes.tiff",
        downscale = True,
        down_scale_factor = 0.2,
        include_height = True,
        include_class=True,
        include_vi = True,
        interpolate = True,
        mask_veg = False,
        rgb_nan = -32768)

    base_folder = "/data/mcclelland/processed/db_data/"
    input_laz_folder = os.path.join(base_folder, "data/norm/")
    output_folder = "/data/mcclelland/processed/dl_metrics/classified_polys/"
    PlantClusterDetector.cluster_all_by_class(input_laz_folder, output_folder, parallel=True)

    print("Success!")

if __name__ == "__main__":
    main()







