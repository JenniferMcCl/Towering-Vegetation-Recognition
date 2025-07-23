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
from modules.las_to_file_creator import LasToFileCreator


def main():
    parser = argparse.ArgumentParser()

    lidar_folder_fuubio = "/home/mcclelland/application_data/more_kacheln/FUUBIO/saskia/"
    lidar_folder_nils = "/home/mcclelland/application_data/more_kacheln/NILS/"
    experim_output_folder = "/home/mcclelland/application_data/more_kacheln/results/"
    cropped_output = "/home/mcclelland/application_data/more_kacheln/results/cropped/"

    #LasToFileCreator.las_to_geotiff(lidar_folder_fuubio + "saskia_area.laz", experim_output_folder + "saskia_area_rgb.tiff")
    LasToFileCreator.las_to_geotiff_p2r_rgb("/home/mcclelland/application_data/more_kacheln/FUUBIO/saskia/1km_555_5928.laz",
                                            experim_output_folder + "1km_555_5928_10_b_rgb_vi_1.0.tiff")

    #LasToFileCreator.las_to_geotiff_dask("/home/mcclelland/application_data/more_kacheln/FUUBIO/saskia/1km_555_5928.laz",
    #                                        experim_output_folder + "1km_555_5928_10_b_rgb_vi_1.0.tiff")

    # This is to normalize by interpolated DEM taking the pixel with ground class values 0
    #PlantClusterDetector.create_normalized_las(input_lidar_aoi_crop,input_lidar_aoi_crop_n)
    #PlantClusterDetector.create_normalized_las(input_lidar_aoi_crop_2, input_lidar_aoi_crop_2_n)

    print("Success!")



if __name__ == "__main__":
    main()




