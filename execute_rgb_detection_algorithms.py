import argparse
import os
import laspy

import numpy as np
import geopandas as gpd

# Raster and Vector access
import rasterio
from shapely.geometry import Point

# ML processing
from deepforest import main

# Visualization
import matplotlib.pyplot as plt

# Internal ld_modules
from ld_modules.las_to_file_creator import LasToFileCreator
from ld_modules.deep_forest_detector import DeepForestDetector
from pathlib import Path

def process_lidar_folders(original_folder, output_base_folder, input_path_test):

    # Merge both folders into one list of paths
    all_files = sorted(Path(original_folder).glob("*.laz"))

    for f_index in range(len(all_files)):
        filename = all_files[f_index].stem  # without extension
        parts = filename.split("_")

        tile_id = None
        try:
            tile_id = parts[1] + "_" + parts[2]
        except Exception as e:
            print(f"Skipping file {all_files[f_index]}, unexpected name format: {e}")
            continue

        filename = all_files[f_index].stem
        t = "deep_frst_det"

        output_path_df_pd_object = output_base_folder /f"{filename}_{t}_1.0_df.pd"
        sample_tiff_output = output_base_folder /f"{filename}_{t}_1.0_rgb.tiff"
        sample_tiff_output_2 = output_base_folder / f"{filename}_{t}_1.0_rgb_corr.tiff"
        output_path_polys_c = output_base_folder / f"{filename}_{t}_150_15_det_circ_1.0.geojson"
        output_path_polys = output_base_folder / f"{filename}_{t}_150_15_det_squ_1.0.geojson"

        try:
            input_path = str(all_files[f_index])
            LasToFileCreator.las_to_rgb_geotiff(input_path, sample_tiff_output, downscale=True, down_scale_factor=1.0)
            LasToFileCreator.match_geotiff_histogramm(sample_tiff_output, input_path_test, sample_tiff_output_2)

            detector = DeepForestDetector()
            detector.prepare_and_execute_df(input, str(output_path_df_pd_object),
                                                    str(sample_tiff_output_2),
                                                      str(output_path_polys),
                                                      str(output_path_polys_c))

        except Exception as e:
            print(f"Skipping type {filename}, processing failed: {e}")


def main_execution():
    parser = argparse.ArgumentParser()

    # Path for deepforest result
    output_path_df_pd_folder = "/home/mcclelland/application_data/deepforest_output/deepforest/"

    # Image paths for deepforest
    output_path_df_results = "/home/mcclelland/application_data/deepforest_output/"
    output_path_df_pd_object = output_path_df_pd_folder + "altesland1_pd.geojson"

    # Paths to test file
    input_path_test = output_path_df_results + "test_tiled.tif"
    sample_tiff_output = output_path_df_results + "test_tiled_2_160_13_0.5.tiff"
    output_path_polys = output_path_df_results + "test_tiled_2_160_13_det_squ_0.5.geojson"
    output_path_polys_c = output_path_df_results + "test_tiled_160_13_det_circ_0.5.geojson"

    # Small cropped area
    # output_path_df_pd_object = output_path_df_pd_folder + "cropped_pd.geojson"
    #input_path = "/home/mcclelland/application_data/crop_output/1km_537_5931_crop_sin_trees_2.las"
    input_path = "/home/mcclelland/application_data/digi_z_lidar/altes_land/altesland1.las"
    sample_tiff_output = output_path_df_results + "altesland1_1.0.tiff"
    sample_tiff_output_2 = output_path_df_results + "altesland1_corr_1.0.tiff"
    output_path_polys = output_path_df_results + "altesland1_150_15_det_squ_1.0.geojson"
    output_path_polys_c = output_path_df_results + "altesland1_150_15_det_circ_1.0.geojson"

    # Paths for saskia
    # output_path_df_pd_object = output_path_df_pd_folder + "saskia1_pd.geojson"
    # input_path = "/home/mcclelland/application_data/more_kacheln/FUUBIO/saskia/saskia1.laz"
    # sample_tiff_output = "/home/mcclelland/application_data/more_kacheln/results/saskia1_100_15.tiff"
    # output_path_polys = "/home/mcclelland/application_data/more_kacheln/results/saskia1_100_15_det_squ.geojson"
    # output_path_polys_c = "/home/mcclelland/application_data/more_kacheln/results/saskia1_100_15_det_circ.geojson"

    # Path for NIl
    # input_path = "/home/mcclelland/application_data/more_kacheln/NILS/hamburg1.las"
    # output_path_df_pd_object = output_path_df_pd_folder + "hamburg150_15_pd.geojson"
    # sample_tiff_output = "/home/mcclelland/application_data/more_kacheln/results/hamburg1_1.0.tiff"
    # sample_tiff_output_2 = "/home/mcclelland/application_data/more_kacheln/results/hamburg1_1.0_corr.tiff"
    # output_path_polys = "/home/mcclelland/application_data/more_kacheln/results/hamburg1_150_15_det_squ_1.0.geojson"
    # output_path_polys_c = "/home/mcclelland/application_data/more_kacheln/results/hamburg1_150_15_det_circ_1.0.geojson"

    # Paths to example deepforest data
    #sample_img = "/home/mcclelland/miniconda3/envs/deepforest/lib/python3.12/site-packages/deepforest/data/OSBS_029.png"
    #sample_img = "/home/mcclelland/miniconda3/envs/deepforest/lib/python3.12/site-packages/deepforest/data/2019_YELL_2_528000_4978000_image_crop2.png"
    #output_path_det = sample_img.replace(".png", "") + "_det.png"
    # raster_path = "/home/mcclelland/miniconda3/envs/deepforest/lib/python3.12/site-packages/deepforest/data/test_tiled.tif"
    # output_path_det = "/home/mcclelland/application_data/crop_output/" + "test_tiled_det.png"

    #LasToFileCreator.las_to_topview_png(input_path, sample_img_output, downscale=True, down_scale_factor=0.2)
    #LasToFileCreator.las_to_rgb_geotiff(input_path, sample_tiff_output, downscale=False, down_scale_factor=1.0)

    #LasToFileCreator.compare_geotiffs(input_path_test, sample_tiff_output)
    #LasToFileCreator.prepare_geotiff_for_deepforest(sample_tiff_output, input_path_test, sample_tiff_output_2)

    #prepare_and_execute_df(sample_tiff_output, output_path_df_pd_object, output_path_polys, output_path_polys_c)

    original_lidar_folder = "/data/mcclelland/digi_z_original_2/"
    output_path_base = "/data/mcclelland/db_data_2_no_ov/deep_frst_det/"
    process_lidar_folders(original_lidar_folder, Path(output_path_base), input_path_test)







if __name__ == "__main__":
    main_execution()

