#--------------------------------------------------------------------------------------------------------------------------------
# Name:        deep_forest_detector
# Purpose:
#
# Author:      jennifer.mcclelland
#
# Created:     2025
# Copyright:   (c) jennifer.mcclelland 2025
#
#--------------------------------------------------------------------------------------------------------------------------------


import os
import numpy as np

# Raster and Vector access
import rasterio
from shapely.geometry import Point

# ML processing
from deepforest import main

# Visualization
import matplotlib.pyplot as plt

# Internal ld_modules
from ld_modules.las_to_file_creator import LasToFileCreator


class DeepForestDetector:

    def prepare_and_execute_df(self, input_path_tiff, poly_output_path, poly_output_path_c,
                                display_plot=False):

        """This method prepares the given data with a Nan correction before applying the deepforest algorithm.
           There are 2 modes: 1. The model returns an img including the tree mask represented as squares, that will then be plotted.
                              2. The model returns a geojson"""

        output_path_tiff_nan = input_path_tiff.replace(".tiff", "_nan.tiff")

        # Deepforest works with Numpy Nan as Nan
        self.replace_zeros_with_nan(input_path_tiff, output_path_tiff_nan)

        model = main.deepforest()
        model.load_model('weecology/deepforest-tree')

        # Best working parameters on DigiZ-DE LiDar RGB: 150, 0.15
        # Img is either a plot or a Pandas Dataframe
        img = model.predict_tile(output_path_tiff_nan, return_plot=display_plot, patch_size=150, patch_overlap=0.15)

        if not display_plot:
            # Deepforest works on image coordinates, transformation must be done to original geotiff system.
            # Warning is given that crs is not set although this is done here in "replace_zeros_with_nan" before executing "predict_tile"
            # Ignore user warning: "crs" not provided.
            img, transform = LasToFileCreator.predictions_to_geospatial(img, output_path_tiff_nan)

            # Save original output in raster coordinates as squares per tree detection.
            img.to_file(poly_output_path, driver="GeoJSON")

            # Save output in raster coordinates as circles per tree detection
            self.save_as_det_tree_cirles(img, poly_output_path_c, transform)
        else:
            self.show_as_plot(img)

    def detect_tree_tops(self, input_path, sample_tiff_output, input_path_test,
                         sample_tiff_output_2, output_path_polys, output_path_polys_c):

        LasToFileCreator.las_to_rgb_geotiff(input_path, sample_tiff_output, downscale=False)

        # This is to compare the image characteristics of the test file with the created raster file.
        # These characteristics influence how DF works.
        LasToFileCreator.compare_geotiffs(input_path_test, sample_tiff_output)

        # The histogramm has the strongest influence, here the histogramm is adapted to the test file histogramm
        LasToFileCreator.match_geotiff_histogramm(sample_tiff_output, input_path_test, sample_tiff_output_2)

        self.prepare_and_execute_df(sample_tiff_output_2, output_path_polys, output_path_polys_c)

    def replace_zeros_with_nan(self, input_tif, output_tif, nan_val=np.nan):
        """
        Opens a GeoTIFF, sets all zero values to NaN, and saves the result as a new GeoTIFF.
            Parameters:
            input_tif (str): Path to the input GeoTIFF.
            output_tif (str): Path to save the output GeoTIFF.
        """
        with rasterio.open(input_tif) as src:
            profile = src.profile
            data = src.read()

            # Replace 0s with NaN
            data = data.astype('float32')  # Ensure float32 to support NaN
            data[data == 0] = nan_val

            # Update profile to reflect float32 data
            profile.update(dtype='float32', nodata=np.nan)

            # Save new raster
            with rasterio.open(output_tif, 'w', **profile) as dst:
                dst.crs = "EPSG:25832"
                dst.write(data)

        print(f"Saved processed GeoTIFF to {output_tif}")

    def bounding_box_to_circle(self, xmin, ymin, xmax, ymax, transform_affine):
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

    def save_as_det_tree_cirles(self, gdf, output_path, transform):
        """Create a GeoJSON with circular geometries based on DeepForest predictions."""

        # Replace geometry with circular representation
        gdf["geometry"] = gdf.apply(
            lambda row: self.bounding_box_to_circle(row["xmin"], row["ymin"], row["xmax"], row["ymax"], transform),
            axis=1
        )

        # Save to GeoJSON
        gdf.to_file(output_path, driver="GeoJSON")
        print(f"✅ GeoJSON with {len(gdf)} circular features written to {output_path}")

    def show_as_plot(self, img):
        """Plot the predictions"""

        # predict_image returns plot in BlueGreenRed (opencv style), but matplotlib likes RedGreenBlue, switch the channel order.
        # Many functions in deepforest will automatically perform this flip for you and give a warning.

        plt.figure(figsize=(10, 10))  # optional: adjust size
        plt.imshow(img[:, :, ::-1])  # switch BGR to RGB
        plt.axis('off')  # optional: remove axis
        plt.show()
