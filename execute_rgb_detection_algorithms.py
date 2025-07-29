import argparse, os

from albumentations import downscale
from deepforest import main
from deepforest import get_data
import matplotlib.pyplot as plt
import cv2
from PIL import Image
from modules.las_to_file_creator import LasToFileCreator
import geopandas as gpd
from shapely.geometry import Point
from shapely.geometry.polygon import Polygon

import rasterio
import numpy as np


def replace_zeros_with_nan(input_tif, output_tif):
    """
    Opens a GeoTIFF, sets all zero values to NaN, and saves the result as a new GeoTIFF.

    Parameters:
    input_tif (str): Path to the input GeoTIFF.
    output_tif (str): Path to save the output GeoTIFF.
    """
    with rasterio.open(input_tif) as src:
        profile = src.profile
        data = src.read()  # shape: (bands, rows, cols)

        # Replace 0s with NaN
        data = data.astype('float32')  # Ensure float32 to support NaN
        data[data == 0] = np.nan

        # Update profile to reflect float32 data
        profile.update(dtype='float32', nodata=np.nan)

        # Save new raster
        with rasterio.open(output_tif, 'w', **profile) as dst:
            dst.crs = "EPSG:25832"
            dst.write(data)

    print(f"Saved processed GeoTIFF to {output_tif}")


def img_to_file(img, output_path):
    # This is to save predictions as png
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.imsave(output_path, img[:, :, ::-1])
    print(f"Saved tree detected RGB image to {output_path}")

def bounding_box_to_circle(xmin, ymin, xmax, ymax, transform_affine):
    """Create a circle geometry in real-world coordinates."""
    # Center in pixel space
    cx_pixel = (xmin + xmax) / 2
    cy_pixel = (ymin + ymax) / 2
    radius_pixel = max(xmax - xmin, ymax - ymin) / 2

    # Convert center point to real-world coordinates using affine
    cx_geo, cy_geo = rasterio.transform.xy(transform_affine, cy_pixel, cx_pixel)

    # Scale pixel radius to real-world units (optional, depends on CRS units)
    pixel_size_x = transform_affine.a
    radius_geo = radius_pixel * pixel_size_x  # assuming square pixels

    # Create circle as buffered point
    circle = Point(cx_geo, cy_geo).buffer(radius_geo)
    return circle

def save_as_det_tree_cirles(gdf, output_path, transform):
    """Create a GeoJSON with circular geometries based on DeepForest predictions."""
    # Replace geometry with circular representation
    gdf["geometry"] = gdf.apply(
        lambda row: bounding_box_to_circle(row["xmin"], row["ymin"], row["xmax"], row["ymax"], transform),
        axis=1
    )

    # Save to GeoJSON
    gdf.to_file(output_path, driver="GeoJSON")
    print(f"✅ GeoJSON with {len(gdf)} circular features written to {output_path}")


def show_as_plot(img):
    # This is to plot the predictions
    # predict_image returns plot in BlueGreenRed (opencv style), but matplotlib likes RedGreenBlue, switch the channel order.
    # Many functions in deepforest will automatically perform this flip for you and give a warning.
    plt.figure(figsize=(10, 10))  # optional: adjust size
    plt.imshow(img[:, :, ::-1])  # switch BGR to RGB
    plt.axis('off')  # optional: remove axis
    plt.show()

def prepare_and_execute_df(output_path_tiff, pandas_output_path, poly_output_path, poly_output_path_c,
                           extract_dp_result=True, return_plot = False):

    output_path_tiff_nan = output_path_tiff.replace(".tiff", "_nan.tiff")
    replace_zeros_with_nan(output_path_tiff, output_path_tiff_nan)

    output_path_tiff_2 = output_path_tiff.replace(".tiff", "_det.tiff")

    if extract_dp_result:
        model = main.deepforest()
        model.load_model('weecology/deepforest-tree')


        # img = model.predict_image(path=output_path_prep, return_plot=return_plot)
        img = model.predict_tile(output_path_tiff_nan, return_plot=return_plot, patch_size=300, patch_overlap=0.25)

        if not return_plot:
            # Save output so that deepforest only has to work once
            img.to_file(pandas_output_path, driver="GeoJSON")

            # Deepforest works on image coordinates, transformation must be done to original geotiff system
            img, transform = LasToFileCreator.predictions_to_geospatial(img, output_path_tiff_nan)

    else:
        img = gpd.read_file(pandas_output_path)

    if not return_plot:
        # Save original output in raster coordinates as squares per tree detection
        img.to_file(poly_output_path, driver="GeoJSON")

        # Save output in raster coordinates as circles per tree detection
        save_as_det_tree_cirles(img, poly_output_path_c, transform)
    else:
        output_path_img = output_path_tiff_2.replace(".tiff", ".img")
        #img_to_file(img, output_path_img)
        show_as_plot(img)

def main_execution():
    parser = argparse.ArgumentParser()

    # Path for deepforest result
    pandas_path = "/home/mcclelland/application_data/more_kacheln/results/geopandas/"

    # Image paths for deepforest
    pandas_output = pandas_path + "test_tile_pd.geojson"
    folder = "/home/mcclelland/application_data/deepforest/"
    input_path_test = "/home/mcclelland/application_data/deepforest/test_tiled.tif"
    sample_tiff_output = "/home/mcclelland/application_data/deepforest/test_tiled_2_160_13_0.5.tiff"
    output_path_polys = "/home/mcclelland/application_data/deepforest/test_tiled_2_160_13_det_squ_0.5.geojson"
    output_path_polys_c = "/home/mcclelland/application_data/deepforest/test_tiled_160_13_det_circ_0.5.geojson"

    # Small cropped area
    # pandas_output = pandas_path + "cropped_pd.geojson"
    # input_path = "/home/mcclelland/application_data/crop_output/1km_537_5931_crop_sin_trees_2.las"
    # sample_tiff_output = "/home/mcclelland/application_data/deepforest/1km_537_5931_crop_sin_trees_150_25_1.0.tiff"
    # output_path_polys = "/home/mcclelland/application_data/deepforest/1km_537_5931_crop_sin_trees_150_25_det_squ_1.0.geojson"
    # output_path_polys_c = "/home/mcclelland/application_data/deepforest/1km_537_5931_crop_sin_trees_150_25_det_circ_1.0.geojson"

    # Paths for saskia
    # pandas_output = pandas_path + "saskia1_pd.geojson"
    # input_path = "/home/mcclelland/application_data/more_kacheln/FUUBIO/saskia/saskia1.laz"
    # sample_tiff_output = "/home/mcclelland/application_data/more_kacheln/results/saskia1_100_15.tiff"
    # output_path_polys = "/home/mcclelland/application_data/more_kacheln/results/saskia1_100_15_det_squ.geojson"
    # output_path_polys_c = "/home/mcclelland/application_data/more_kacheln/results/saskia1_100_15_det_circ.geojson"

    # Path for NIl
    input_path = "/home/mcclelland/application_data/more_kacheln/NILS/hamburg1.las"
    pandas_output = pandas_path + "hamburg1_300_25_pd.geojson"
    sample_tiff_output = "/home/mcclelland/application_data/more_kacheln/results/hamburg1_0.5.tiff"
    sample_tiff_output_2 = "/home/mcclelland/application_data/more_kacheln/results/hamburg1_0.5_corr.tiff"
    output_path_polys = "/home/mcclelland/application_data/more_kacheln/results/hamburg1_300_25_det_squ_0.5.geojson"
    output_path_polys_c = "/home/mcclelland/application_data/more_kacheln/results/hamburg1_300_25_det_circ_0.5.geojson"

    # Paths to example deepforest data
    #sample_img = "/home/mcclelland/miniconda3/envs/deepforest/lib/python3.12/site-packages/deepforest/data/OSBS_029.png"
    #sample_img = "/home/mcclelland/miniconda3/envs/deepforest/lib/python3.12/site-packages/deepforest/data/2019_YELL_2_528000_4978000_image_crop2.png"
    #output_path_det = sample_img.replace(".png", "") + "_det.png"
    # raster_path = "/home/mcclelland/miniconda3/envs/deepforest/lib/python3.12/site-packages/deepforest/data/test_tiled.tif"
    # output_path_det = "/home/mcclelland/application_data/crop_output/" + "test_tiled_det.png"

    #LasToFileCreator.las_to_rgb_geotiff(input_path, sample_tiff_output, smooth_shadows=False,
    #                                    smoothing_sigma=1.5)

    #LasToFileCreator.compare_geotiffs(input_path_test, sample_tiff_output)
    #LasToFileCreator.prepare_geotiff_for_deepforest(sample_tiff_output, input_path_test, sample_tiff_output_2)

    prepare_and_execute_df(sample_tiff_output, pandas_output, output_path_polys, output_path_polys_c)

    for i in range(0,0):
        input_path = input_path.replace("saskia1" , "saskia" + str(i))
        pandas_output = pandas_output.replace("saskia1" , "saskia" + str(i))
        sample_tiff_output = sample_tiff_output.replace("saskia1" , "saskia" + str(i))
        output_path_polys = output_path_polys.replace("saskia1" , "saskia" + str(i))
        output_path_polys_c = output_path_polys_c.replace("saskia1" , "saskia" + str(i))

        prepare_and_execute_df(input_path, sample_tiff_output, pandas_output, output_path_polys, output_path_polys_c)





if __name__ == "__main__":
    main_execution()

