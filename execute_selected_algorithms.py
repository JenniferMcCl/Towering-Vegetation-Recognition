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
from segment_lidar import samlidar, view
import datetime
import open3d as o3d
import laspy
import numpy as np
import rasterio

from modules.point_cloud_ops import PointCloudOps
from modules.plant_cluster_detector import PlantClusterDetector
from modules.polygon_line_creator import PolygonLineCreator
import modules.geo_position as geo


def convert_las_to_ply(data_path, data_path_new):

    # TODO: Check if this works
    # Load LAS file
    las = laspy.read(data_path)

    # Extract XYZ (and RGB if available)
    xyz = np.vstack((las.x, las.y, las.z)).transpose()

    # Create Open3D point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)

    # Add RGB if present
    if hasattr(las, 'red'):
        rgb = np.vstack((las.red, las.green, las.blue)).transpose()
        # Normalize from 0–65535 to 0–1
        rgb = rgb / 65535.0
        pcd.colors = o3d.utility.Vector3dVector(rgb)

    # Save to PLY
    o3d.io.write_point_cloud(data_path_new, pcd)

def convert_ply_to_las(data_path,data_path_new):

    # TODO: Check if this works
    # Read PLY
    pcd = o3d.io.read_point_cloud(data_path)
    xyz = np.asarray(pcd.points)
    rgb = np.asarray(pcd.colors)  # Normalized [0, 1]

    # Create LAS header
    header = laspy.LasHeader(point_format=3, version="1.2")  # Format 3 includes RGB

    # Define scale/offset for georeferencing (set to your original)
    header.offsets = np.min(xyz, axis=0)
    header.scales = np.array([0.001, 0.001, 0.001])  # Use same as original LAS

    # Create LAS file
    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]

    # Restore RGB
    las.red = (rgb[:, 0] * 65535).astype(np.uint16)
    las.green = (rgb[:, 1] * 65535).astype(np.uint16)
    las.blue = (rgb[:, 2] * 65535).astype(np.uint16)

    las.write(data_path_new)


def downsample_lidar_per_voxel(data_path, data_path_new, voxel_size):
    # TODO: Check if this works
    # Load your LAS or point cloud
    pcd = o3d.io.read_point_cloud(data_path)  # or .pcd

    # Voxel downsampling (adjust voxel_size for desired resolution)
    downsampled = pcd.voxel_down_sample(voxel_size=voxel_size)

    o3d.io.write_point_cloud(data_path_new, downsampled)


def segment_lidar(input_data_path,output_ras_path, output_label_path, output_seg_path):
    #print(segment_lidar.__doc__)

    viewpoint = view.TopView()
    #viewpoint = view.PinholeView(interactive=True)

    timeBefore = datetime.datetime.now()

    model = samlidar.SamLidar(ckpt_path="/home/mcclelland/sam_vit_h_4b8939.pth",
                               algorithm="segment-geospatial",
                                model_type="vit_h")

    #model = samlidar.SamLidar(ckpt_path="/home/mcclelland/sam_vit_h_4b8939.pth")

    #model.mask.crop_n_layers = 1
    #model.mask.crop_n_points_downscale_factor = 2
    #model.mask.min_mask_region_area = 500
    #model.mask.points_per_side = 10
    #model.mask.pred_iou_thresh = 0.90
    #model.mask.stability_score_thresh = 0.92

    points = model.read(input_data_path)
    cloud, non_ground, ground = model.csf(points)

    labels, *_ = model.segment(points=points, view=viewpoint, image_path=output_ras_path,
                               labels_path=output_label_path)
    model.write(points=points, non_ground=non_ground, ground=ground, segment_ids=labels, save_path=output_seg_path)

    timeAfter = datetime.datetime.now()

    timeForProcessing = timeAfter - timeBefore
    print("The time for complete processing is: %s sec" % (datetime.timedelta(
        seconds=timeForProcessing.seconds)))

def main():
    parser = argparse.ArgumentParser()

    input_lidar = "/home/mcclelland/application_data/1km_537_5930.las"
    output_ply = "/home/mcclelland/application_data/1km_538_5930.ply"
    input_lidar_aoi_crop = "/home/mcclelland/application_data/output/1km_538_5930_cropped.las"
    input_lidar_aoi_downs = "/home/mcclelland/application_data/output/1km_538_5930_crop_downs_center.las"
    example_lidar = "/home/mcclelland/application_data/pointcloud.las"
    input_lidar_aoi_crop_2 = "/home/mcclelland/application_data/output/1km_537_5930_cropped.las"
    input_lidar_aoi_crop_3 = "/home/mcclelland/application_data/output/1km_537_5930_crop_50m.las"

    input_lidar_aoi_crop_n = "/home/mcclelland/application_data/output/1km_538_5930_crop_n.las"
    input_lidar_aoi_crop_2_n = "/home/mcclelland/application_data/output/1km_537_5930_crop_n.las"

    #PlantClusterDetector.create_normalized_las(input_lidar_aoi_crop,input_lidar_aoi_crop_n)
    #PlantClusterDetector.create_normalized_las(input_lidar_aoi_crop_2, input_lidar_aoi_crop_2_n)

    voxel_size = 0.15  # meters (e.g., ~15 cm)
    downsampled_ptc = "/home/mcclelland/application_data/output/1km_538_5930_res_0.15.ply"
    downsampled_las = "/home/mcclelland/application_data/output/1km_538_5930_res_0.15.ply"

    lidar_lab_result = "/home/mcclelland/application_data/output/1km_538_5930_crop_seg_2_lab.tif"
    lidar_seg_result = "/home/mcclelland/application_data/output/1km_538_5930_crop_seg_2.las"
    lidar_ras_result = "/home/mcclelland/application_data/output/1km_538_5930_crop_seg_2_ras.tif"
    example_lab_res = "/home/mcclelland/application_data/output/pointcloud_lab_2.tif"
    example_seg_res = "/home/mcclelland/application_data/output/pointcloud_seg_2.las"
    example_ras_res = "/home/mcclelland/application_data/output/pointcloud_ras_2.tif"
    output_downs_class_geoj = "/home/mcclelland/application_data/output/1km_538_5930_crop_class"
    output_downs_class_geoj_2 = "/home/mcclelland/application_data/output/1km_537_5930_crop_class"
    output_downs_class_geoj_3 = "/home/mcclelland/application_data/output/1km_537_5930_crop_50m_class"

    poly = geo.transfer_geom("/home/mcclelland/application_data/cropped_boundary.geojson", 25832, 4326)

    #PointCloudOps.classify_and_color_las(input_lidar_aoi_crop, 'geojson', output_downs_class_geoj)
    output_path_cluster = "/home/mcclelland/application_data/output/1km_538_5930_crop_cluster_7-70-zFa-zFi_CC_N_HDBSCAN"
    output_path_cluster_2 = "/home/mcclelland/application_data/output/1km_537_5930_crop_cluster_7-70-zFa-zFi_CC_N_HDBSCAN"

    #PlantClusterDetector.detect_plant_clusters_with_dbscan(las_path=input_lidar_aoi_crop_n,output_path=output_path_cluster)
    #PlantClusterDetector.detect_plant_clusters_with_dbscan(las_path=input_lidar_aoi_crop_2_n,
    #                                                       output_path=output_path_cluster_2)

    #PlantClusterDetector.detect_linear_rows_from_centroids(output_path_cluster+".geojson" ,
    #                                                       output_path_cluster+"_det_3.geojson",
    #                                                       k=3, linearity_threshold=0.85)

    PolygonLineCreator.detect_oriented_lines_from_polygons(
        geojson_path=output_path_cluster+".geojson",
        output_path=output_path_cluster+"_orient.geojson",
        output_path_m=output_path_cluster + "_orient_m_5_15.geojson",
        max_angle_diff=5.0,
        max_dist=15.0,
        line_single=True,
        line_merged=True
    )

    #PlantClusterDetector.detect_plant_rows_with_hough(output_path_cluster + "_orient_s.geojson")

    #PointCloudOps.assign_polygon_ids(output_path_cluster + ".geojson", output_path_cluster + "_col.geojson")
    #PointCloudOps.generate_centroid_circles(output_path_cluster + ".geojson", output_path_cluster + "_col_p.geojson")

    #PointCloudOps.detect_plant_nearest_neighbors(input_lidar_aoi_crop)

   # with rasterio.open(example_lab_res, 'r') as src:
    #    image_rgb = src.read()

    #segment_lidar(input_lidar_aoi_crop, lidar_ras_result, lidar_lab_result, lidar_seg_result)
    #segment_lidar(example_lidar, example_ras_res, example_lab_res, example_seg_res)

    #PointCloudOps.display_point_cloud(input_lidar_aoi_crop, "", False, class_column="classification")

    print("Success!")



if __name__ == "__main__":
    main()




