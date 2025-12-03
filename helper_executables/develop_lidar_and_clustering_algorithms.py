#--------------------------------------------------------------------------------------------------------------------------------
# Name:        execute_selected_algorithms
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

from ld_modules.plant_cluster_detector import PlantClusterDetector
from ld_modules.polygon_line_creator import PolygonLineCreator
from ld_modules.plant_detector import PlantDetector
from ld_modules.point_cloud_ops import PointCloudOps


def main():

    # These are the paths to user/example data used for development before moving to general data area.
    # Used pdal pipeline geojsons to downsample and crop original data for faster processing and testing.
    # Still working on "larger" las vs. "smaller" laz.

    lidar_folder = "/home/mcclelland/application_data/digi_z_lidar/"
    cropped_folder =  "/home/mcclelland/application_data/crop_output/"
    experim_output_folder = "/home/mcclelland/application_data/experim_output/"

    input_lidar = lidar_folder + "1km_538_5930.las"
    input_lidar_aoi_crop = cropped_folder + "1km_538_5930_cropped.las"
    input_lidar_aoi_downs = cropped_folder + "1km_538_5930_crop_downs_center.las"

    example_lidar = lidar_folder + "pointcloud.las"
    input_lidar_aoi_crop_2 = cropped_folder + "1km_537_5930_cropped.las"
    input_lidar_aoi_crop_3 = cropped_folder + "1km_537_5930_crop_50m.las"

    # Paths for normalized las
    input_lidar_n = lidar_folder + "1km_538_5930_n.las"
    input_lidar_aoi_crop_n = cropped_folder + "1km_538_5930_crop_n.las"
    input_lidar_aoi_crop_2_n = cropped_folder + "1km_537_5930_crop_n.las"

    input_lidar_merged = lidar_folder + "altes_land.las"
    input_lidar_downs = cropped_folder + "altes_land_downs_center.las"
    input_lidar_merged_n = cropped_folder + "altes_land_downs_center_n.las"


    input_lidar_aoi_downs = cropped_folder + "1km_538_5930_n_downs_center.las"

    input_lidar_aoi_trees = cropped_folder + "1km_537_5931_crop_sin_trees_2.las"

    # This is to normalize by interpolated DEM taking the pixel with ground class values 2
    # This was replaced by more general method in LasToFileCreator class
    # PlantClusterDetector.create_normalized_las(input_lidar_aoi_downs,input_lidar_merged_n)
    # PlantClusterDetector.create_normalized_las(input_lidar_aoi_crop_2, input_lidar_aoi_crop_2_n)

    lidar_lab_result = cropped_folder + "1km_538_5930_crop_seg_2_lab.tif"
    lidar_seg_result = cropped_folder + "1km_538_5930_crop_seg_2.las"
    lidar_ras_result = cropped_folder + "1km_538_5930_crop_seg_2_ras.tif"
    example_lab_res = cropped_folder + "pointcloud_lab_2.tif"
    example_seg_res = cropped_folder + "pointcloud_seg_2.las"
    example_ras_res = cropped_folder + "pointcloud_ras_2.tif"
    output_downs_class_geoj = cropped_folder + "1km_538_5930_crop_class"
    output_downs_class_geoj_2 = cropped_folder + "1km_537_5930_crop_class"
    output_downs_class_geoj_3 = cropped_folder + "1km_537_5930_crop_50m_class"

    output_path_cluster = experim_output_folder + "1km_538_5930_cluster_50-70-zFa-zFi_CC_N_HDBSCAN"
    output_path_cluster_2 = experim_output_folder + "1km_538_5930_n_downs_7-70-zFa-zFi_CC_N_HDBSCAN"
    output_path_det_trees = experim_output_folder + "1km_538_5930_n_downs_trees_2.0_max_det.geojson"
    output_path_det_trees_2 = experim_output_folder + "1km_537_5930_n_downs_trees_2.5_cl_3_4_5_max_det.geojson"
    #input_path_lines = "/home/mcclelland/application_data/experim_output/1km_538_5930_cluster_50-70-zFa-zFi_CC_N_HDBSCAN_sm_polys_3_ori_s_a2.3_l2.0_m_ad5_mp3.geojson"

    # This is to create either a las or geojson file where the points are colored by their given classification
    PointCloudOps.classify_and_color(input_lidar_aoi_crop, 'geojson', output_downs_class_geoj)

    detector = PlantDetector(
        resolution=0.5,
        min_tree_height=2.0,
        max_tree_height=20.0,
        use_class_filter=True,
        vegetation_classes={3,4,5}  # LAS classes: 3,4,5 = low, mid, high vegetation
    )

    detector.create_tree_tops(input_lidar_aoi_crop_n, output_path_det_trees, False)

    dbscan = False

    if dbscan:
        #This detects clusters with either DBSCAN or HDBSCN depending on the given parameters
        PlantClusterDetector.detect_plant_clusters_with_dbscan(las_path=input_lidar_aoi_downs,
                                                               output_path=output_path_cluster,
                                                               eps=0.7,
                                                               min_samples=70,
                                                               use_height=False,
                                                               all_classes=False,
                                                               create_geojson=True,
                                                               filter_height=True,
                                                               concav_hull=True,
                                                               epsg="25832",
                                                               use_hdbscan=True,
                                                               min_cluster_size=50)

    # Create geojson with ids for all polygons in given geojson
    PointCloudOps.assign_polygon_ids(output_path_cluster + ".geojson", output_path_cluster + "_col.geojson")

    # Create geojson with ids for all central points of polygons in given geojson
    PointCloudOps.generate_centroid_circles(output_path_cluster + ".geojson", output_path_cluster + "_col_p.geojson")

    # This removes large and connected polygons from given geojson and creates geojson of result.
    PlantClusterDetector.remove_large_and_connected_polygons(output_path_cluster + ".geojson", 1000, output_path_cluster+ "_sm_polys_3.geojson",
                                                             True)

    # This detects line like polygon from given geojson above and given size, with a given alpha and creates 2 output geojsons.
    # 1. contains lines through all line like polygons detected, 2. contains all merged lines that are in given perpendicular
    # and maximum distance to each other
    PolygonLineCreator.detect_oriented_lines_from_polygons(
       geojson_path=output_path_cluster+"_sm_polys_3.geojson",
       output_path=output_path_cluster+"_sm_polys_3_ori_s_a2.3_l2.0.geojson",
       output_path_m=output_path_cluster + "_sm_polys_3_ori_s_a2.3_l2.0_m_ad5_mp3.geojson",
       max_angle_diff=5.0,
       max_perp_diff=3.0,
       max_dist=100.0,
       alpha=2.0,
       min_length=2.0,
       line_single=True,
       line_merged=True
    )

    PolygonLineCreator.cluster_lines_to_concave_hulls(output_path_cluster + "_sm_polys_3_ori_s_a2.3_l2.0_m_ad5_mp3.geojson",
                                                   output_path_cluster + "_sm_polys_3_ori_s_a2.3_l2.0_m_ad5_mp3_cl_3.geojson",
                                                    max_angle_diff_deg=20.0,
                                                    max_perp_dist=20.0,
                                                    max_center_dist=50.0,
                                                    alpha_scale=1.5,
                                                    use_centers_from_points=False
                                                    )

    # This is to display a las file with open 3D either by RGB or contained classification
    # TODO: Fix driver error. Started crashing when used from FastAPI.
    PointCloudOps.display_point_cloud(input_lidar_aoi_crop, "", False, class_column="classification")

    print("Success!")

if __name__ == "__main__":
    main()




