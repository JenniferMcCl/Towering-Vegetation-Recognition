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

def convert_las_to_ply(data_path, data_path_new):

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

    # Load your LAS or point cloud
    pcd = o3d.io.read_point_cloud(data_path)  # or .pcd

    # Voxel downsampling (adjust voxel_size for desired resolution)
    downsampled = pcd.voxel_down_sample(voxel_size=voxel_size)

    o3d.io.write_point_cloud(data_path_new, downsampled)


def segment_lidar(input_data_path,output_ras_path, output_label_path, output_seg_path):
    print(segment_lidar.__doc__)

    viewpoint = view.TopView()

    timeBefore = datetime.datetime.now()

    model = samlidar.SamLidar(ckpt_path="sam_vit_h_4b8939.pth")
    points = model.read(input_data_path)
    cloud, non_ground, ground = model.csf(points, class_threshold=0.1)

    labels, *_ = model.segment(points=points, view=viewpoint, image_path=output_ras_path,
                               labels_path=output_label_path)
    model.write(points=points, non_ground=non_ground, ground=ground, segment_ids=labels, save_path=output_seg_path)

    timeAfter = datetime.datetime.now()

    timeForProcessing = timeAfter - timeBefore
    print("The time to collect all training and testing is: %s sec" % (datetime.timedelta(
        seconds=timeForProcessing.seconds)))

def main():
    parser = argparse.ArgumentParser()

    input_lidar = "/home/mcclelland/application_data/1km_537_5930.las"
    output_ply = "/home/mcclelland/application_data/1km_537_5930.ply"

    #convert_las_to_ply(input_lidar, output_ply)

    voxel_size = 0.15  # meters (e.g., ~15 cm)
    downsampled_ptc = "/home/mcclelland/application_data/output/1km_538_5930_res_0.15.ply"
    downsampled_las = "/home/mcclelland/application_data/output/1km_538_5930_res_0.15.ply"

    lidar_lab_result = "/home/mcclelland/application_data/output/1km_538_5930_lab.tif"
    lidar_seg_result = "/home/mcclelland/application_data/output/1km_538_5930_seg.las"
    lidar_ras_result = "/home/mcclelland/application_data/output/1km_538_5930_ras.tif"

    #downsample_lidar_per_voxel(output_ply, downsampled_ptc, voxel_size)

    convert_ply_to_las(downsampled_ptc, downsampled_las)

    print("Success!")

    #segment_lidar(input_lidar, lidar_ras_result, lidar_lab_result, lidar_seg_result)



if __name__ == "__main__":
    main()




