#--------------------------------------------------------------------------------------------------------------------------------
# Name:        test_and_execute_deep_forest
# Purpose:
#
# Author:      jennifer.mcclelland
#
# Created:     2025
# Copyright:   (c) jennifer.mcclelland 2025
#
# This is the executable used to test and develop algorithms in user data area.
#
#--------------------------------------------------------------------------------------------------------------------------------

from pathlib import Path

# Internal ld_modules
from ld_modules.las_to_file_creator import LasToFileCreator
from ld_modules.deep_forest_detector import DeepForestDetector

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

        sample_tiff_output = output_base_folder /f"{filename}_{t}_1.0_rgb.tiff"
        sample_tiff_output_2 = output_base_folder / f"{filename}_{t}_1.0_rgb_corr.tiff"
        output_path_polys_c = output_base_folder / f"{filename}_{t}_150_15_det_circ_1.0.geojson"
        output_path_polys = output_base_folder / f"{filename}_{t}_150_15_det_squ_1.0.geojson"

        try:
            input_path = str(all_files[f_index])
            LasToFileCreator.las_to_rgb_geotiff(input_path, str(sample_tiff_output), downscale=True, down_scale_factor=1.0)

            # Tried to match histogramm to test to get better results
            LasToFileCreator.match_geotiff_histogramm(str(sample_tiff_output), input_path_test, str(sample_tiff_output_2))

            detector = DeepForestDetector()
            detector.prepare_and_execute_df(str(sample_tiff_output_2), str(output_path_polys), str(output_path_polys_c))

        except Exception as e:
            print(f"Skipping type {filename}, processing failed: {e}")


def main_execution():

    # Image paths for deepforest
    output_path_df_results = "/home/mcclelland/application_data/deepforest_output/"

    # Paths to test file
    # In DF package
    # raster_path = "/home/mcclelland/miniconda3/envs/deepforest/lib/python3.12/site-packages/deepforest/data/test_tiled.tif"

    # Locally stored
    input_path_test = output_path_df_results + "test_tiled.tif"
    sample_tiff_output = output_path_df_results + "test_tiled_150_15_1.0.tiff"
    output_path_polys = output_path_df_results + "test_tiled_150_15_det_squ_1.0.geojson"
    output_path_polys_c = output_path_df_results + "test_tiled_150_15_det_circ_1.0.geojson"

    # Small cropped area to test on
    # input_path = "/home/mcclelland/application_data/crop_output/1km_537_5931_crop_sin_trees.las"

    # Single file to execute DF on.
    input_path = "/home/mcclelland/application_data/digi_z_lidar/altes_land/altesland1.las"
    sample_tiff_output = output_path_df_results + "altesland1_1.0.tiff"
    sample_tiff_output_2 = output_path_df_results + "altesland1_corr_1.0.tiff"
    output_path_polys = output_path_df_results + "altesland1_150_15_det_squ_1.0.geojson"
    output_path_polys_c = output_path_df_results + "altesland1_150_15_det_circ_1.0.geojson"

    DeepForestDetector().detect_tree_tops(input_path, sample_tiff_output, input_path_test, sample_tiff_output_2,
                                          output_path_polys,
                                          output_path_polys_c)

    # Folder with multiple files to execute DF on
    original_lidar_folder = "/data/mcclelland/digi_z_original_3/"
    output_path_base = "/data/mcclelland/db_data_3_no_ov/deep_frst_det/"
    process_lidar_folders(original_lidar_folder, Path(output_path_base), input_path_test)


if __name__ == "__main__":
    main_execution()

