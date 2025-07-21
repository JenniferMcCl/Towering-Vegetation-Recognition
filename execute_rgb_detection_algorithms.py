import argparse, os

from albumentations import downscale
from deepforest import main
from deepforest import get_data
import matplotlib.pyplot as plt
import cv2
from PIL import Image
from modules.las_to_file_creator import LasToFileCreator

def img_to_file(img, output_path):
    # This is to save predictions as png
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.imsave(output_path, img[:, :, ::-1])
    print(f"Saved tree detected RGB image to {output_path}")

def show_as_plot(img):
    # This is to plot the predictions
    # predict_image returns plot in BlueGreenRed (opencv style), but matplotlib likes RedGreenBlue, switch the channel order.
    # Many functions in deepforest will automatically perform this flip for you and give a warning.
    plt.figure(figsize=(10, 10))  # optional: adjust size
    plt.imshow(img[:, :, ::-1])  # switch BGR to RGB
    plt.axis('off')  # optional: remove axis
    plt.show()

def main_execution():
    parser = argparse.ArgumentParser()

    input_png = "/home/mcclelland/application_data/crop_output/1km_538_5930_crop_n_2.png"
    input_png = "/home/mcclelland/application_data/digi_z_lidar/1km_538_5930.png"
    input_png = "/home/mcclelland/application_data/crop_output/1km_537_5931_crop_sin_trees_2_d.png"
    output_path = "/home/mcclelland/application_data/crop_output/1km_538_5930_crop_n_2_tree_det.png"
    output_path = input_png.replace(".png", "") + ".png"
    output_path_prep = input_png.replace(".png", "") + "_prep.png"

    # Image paths for deepforest
    folder = "/home/mcclelland/application_data/deepforest/"
    sample_trees = folder + "trees.PNG"
    output_path_prep = sample_trees.replace(".PNG", "") + "_prep_h.png"
    output_path_det = output_path_prep.replace(".png", "") + "_det.png"

    sample_las_trees = "/home/mcclelland/application_data/crop_output/1km_537_5931_crop_sin_trees_2.las"
    sample_tiff_output = "/home/mcclelland/application_data/crop_output/1km_537_5931_crop_sin_trees_2.tiff"
    sample_tiff_output = "/home/mcclelland/application_data/more_kacheln/results/hamburg2.tiff"
    output_path_det = folder + "1km_537_5931_crop_sin_trees_2_t_det_100_15.png"
    output_path_det = "/home/mcclelland/application_data/more_kacheln/results/hamburg2_det_100_15.png"
    #LasToFileCreator.las_to_geotiff(sample_las_trees, sample_tiff_output, gamma=1.0, smooth_shadows=False, smoothing_sigma=1.5)

    # Paths to example deepforest data
    #sample_img = "/home/mcclelland/miniconda3/envs/deepforest/lib/python3.12/site-packages/deepforest/data/OSBS_029.png"
    #sample_img = "/home/mcclelland/miniconda3/envs/deepforest/lib/python3.12/site-packages/deepforest/data/2019_YELL_2_528000_4978000_image_crop2.png"
    #output_path_det = sample_img.replace(".png", "") + "_det.png"
    # raster_path = "/home/mcclelland/miniconda3/envs/deepforest/lib/python3.12/site-packages/deepforest/data/test_tiled.tif"
    # output_path_det = "/home/mcclelland/application_data/crop_output/" + "test_tiled_det.png"

    #LasToFileCreator.compare_images(sample_img, sample_2)
    #LasToFileCreator.prepare_image_for_deepforest(sample_trees, sample_img, output_path_prep, gamma=0.45455, apply_histogram_matching=False, black_clip_threshold=20)

    model = main.deepforest()
    model.load_model('weecology/deepforest-tree')

    # model.use_release()
    # print("Current device is {}".format(model.device))
    # model.to("cuda")
    # print("Current device is {}".format(model.device))

    # img = model.predict_image(path=output_path_prep, return_plot=True)
    img = model.predict_tile(sample_tiff_output, return_plot=True, patch_size=150, patch_overlap=0.25)

    img_to_file(img, output_path_det)
    show_as_plot(img)

if __name__ == "__main__":
    main_execution()

