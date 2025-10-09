#--------------------------------------------------------------------------------------------------------------------------------
# Name:        point_cloud_ops
# Purpose:
#
# Author:      jennifer.mcclelland
#
# Created:     2025
# Copyright:   (c) jennifer.mcclelland 2025
#
#--------------------------------------------------------------------------------------------------------------------------------
import datetime

import numpy as np
import geopandas as gpd
import geojson
import laspy

from shapely.geometry import Point, Polygon
from scipy.spatial import ConvexHull
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN

import matplotlib.pyplot as plt

import os
os.environ["OPEN3D_CPU_RENDERING"] = "true"
os.environ["DISPLAY"] = ""
import open3d as o3d
from PIL import Image, ImageEnhance

class PointCloudOps:
    """
    Point cloud operations for visualization, classification coloring,
    and GeoJSON/LAS conversion using LiDAR point clouds.
    """

    DEFAULT_CLASS_COLOR_MAP = {
        0: (200, 200, 255),  # Power lines
        1: (255, 0, 255),    # Other/Bridges
        2: (150, 75, 0),     # Ground
        3: (100, 200, 100),  # Vegetation low
        4: (50, 150, 50),    # Vegetation medium
        5: (0, 100, 0),      # Vegetation high
        6: (128, 128, 128),  # Buildings
        7: (255, 165, 0),    # Objects over ground
        8: (0, 0, 255),      # Water
        9: (255, 255, 0),    # Bridges/Other
    }

    @staticmethod
    def render_pointcloud_matplotlib(points, colors, output_path):
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        ax.scatter(points[:, 0], points[:, 1], points[:, 2],
                   c=colors, s=0.5, linewidth=0)
        ax.set_axis_off()
        plt.savefig(output_path, bbox_inches="tight", pad_inches=0)
        plt.close(fig)

    # This is to render pointclouds with open3d
    @staticmethod
    def render_pointcloud(input_path, output_path):

        """Return inline HTML or display rendered laz or las file as plot for PC from given path.
        Inline HTML Link must be pasted in new browser tab to load PC image.
        Rendering takes a while since PC are very high resolution."""

        # Load point cloud
        pcd = o3d.geometry.PointCloud()  # or .las converted to ply
        las = laspy.read(input_path)

        points = np.vstack((las.x, las.y, las.z)).T

        # Color logic (same as yours)
        if hasattr(las, 'red') and hasattr(las, 'green') and hasattr(las, 'blue'):
            colors_raw = np.vstack((las.red, las.green, las.blue)).T.astype(np.float32)
            max_val = np.max(colors_raw)
            divisor = 65535.0 if max_val > 255 else 255.0
            colors_scaled = np.clip(colors_raw / divisor, 0.0, 1.0)
        else:
            print("LAS file contains no RGB information. Assigning default gray.")
            colors_scaled = np.ones_like(points) * 0.5

        PointCloudOps.render_pointcloud_matplotlib(points, colors_scaled, output_path)

        #pcd.points = o3d.utility.Vector3dVector(points)
        #pcd.colors = o3d.utility.Vector3dVector(colors_scaled)
        #img = PointCloudOps._render_pointcloud_to_image(pcd)

        # Convert to NumPy and plot using matplotlib
        #np_img = np.asarray(img)
        #fig, ax = plt.subplots()
        #ax.axis('off')
        #ax.imshow(np_img)
        #plt.savefig(output_path, format='png', bbox_inches='tight', pad_inches=0)
        #plt.close(fig)

    @staticmethod
    def _render_pointcloud_to_image(pcd, width=1920, height=1080, background=[0, 0, 0, 1], factor=0.5):

        # Create renderer
        renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)

        # Scene & Material
        scene = renderer.scene
        scene.set_background(np.array(background, dtype=np.float32))
        mat = o3d.visualization.rendering.MaterialRecord()
        mat.shader = "defaultUnlit"

        # Add point cloud
        scene.add_geometry("pcd", pcd, mat)

        # Get bounding box and center
        bbox = pcd.get_axis_aligned_bounding_box()
        center = bbox.get_center()
        center[1] += 100.0

        extent = bbox.get_extent()

        # Compute distance to "zoom"
        distance = max(extent) * factor
        angle_rad = np.deg2rad(-45)
        lookat = np.array(center, dtype=np.float32)
        eye = lookat + np.array([
            0,  # X
            distance * np.sin(angle_rad),  # Y
            distance * np.cos(angle_rad)  # Z
        ])
        up = np.array([0, -1, 0], dtype=np.float32)

        # Setup camera
        renderer.setup_camera(60.0, lookat, eye, up)

        # Render and return as image
        img = renderer.render_to_image()
        img_np = np.asarray(img)
        img_pil = Image.fromarray(img_np)

        lut = [int((i / 255.0) ** (1 / 1.0) * 255) for i in range(256)]
        img_gam = img_pil.point(lut * 3)

        enhancer = ImageEnhance.Contrast(img_gam)

        img_enhanced = enhancer.enhance(1.0)
        return img_enhanced.rotate(180)

    @staticmethod
    def view_pointcloud():
        """
        Load and visualize a sample point cloud using Open3D.
        """
        sample_ply_data = o3d.data.PLYPointCloud()
        pcd = o3d.io.read_point_cloud(sample_ply_data.path)

        o3d.visualization.draw_geometries([pcd],
                                          zoom=0.3412,
                                          front=[0.4257, -0.2125, -0.8795],
                                          lookat=[2.6172, 2.0475, 1.532],
                                          up=[-0.0694, -0.9768, 0.2024])

    @staticmethod
    def display_point_cloud(data_path, debug_path, show_classes=True, class_column="segment_id"):
        """
        Visualizes a LAS point cloud using Open3D.

        :param data_path: Path to LAS file.
        :param debug_path: Output path for saving point cloud.
        :param show_classes: Whether to color points by class/segment.
        :param class_column: Either 'segment_id' or 'classification'.
        """
        las = laspy.read(data_path)
        points = np.vstack((las.x, las.y, las.z)).T

        if hasattr(las, 'red') and hasattr(las, 'green') and hasattr(las, 'blue'):
            colors_raw = np.vstack((las.red, las.green, las.blue)).T.astype(np.float32)
            max_val = np.max(colors_raw)
            divisor = 65535.0 if max_val > 255 else 255.0
            colors_scaled = np.clip(colors_raw / divisor, 0.0, 1.0)
        else:
            print("⚠️ LAS file contains no RGB information. Assigning default gray.")
            colors_scaled = np.ones_like(points) * 0.5

        if show_classes and (hasattr(las, "segment_id") or hasattr(las, "classification")):
            seg_ids = las.segment_id if class_column == "segment_id" else las.classification
            unique_ids = np.unique(seg_ids)
            cmap = plt.get_cmap('tab20')
            id_to_color = {uid: cmap(i % 20)[:3] for i, uid in enumerate(unique_ids)}
            colors_scaled = np.array([id_to_color[sid] for sid in seg_ids])

        valid_mask = ~np.all(points == 0.0, axis=1)
        points = points[valid_mask]
        colors_scaled = colors_scaled[valid_mask]

        print(f"Point cloud has {len(points)} points")
        print(f"Color min/max: {colors_scaled.min(axis=0)} / {colors_scaled.max(axis=0)}")

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors_scaled)

        o3d.io.write_point_cloud(debug_path, pcd)

        vis = o3d.visualization.Visualizer()
        vis.create_window(width=1000, height=700)
        vis.add_geometry(pcd)
        vis.get_view_control().set_lookat(pcd.get_center())
        vis.get_view_control().set_front([0, 0, -1])
        vis.get_view_control().set_up([0, -1, 0])
        vis.get_view_control().set_zoom(0.05)
        render = vis.get_render_option()
        render.point_size = 1
        render.background_color = np.asarray([0, 0, 0])

        vis.run()
        vis.destroy_window()

    @staticmethod
    def points_to_geojson(points, classes, output_path):
        """
        Converts point cloud to GeoJSON points colored by class.
        """
        features = []
        for i in range(points.shape[0]):
            x, y, z = points[i]
            cls = int(classes[i])
            color = PointCloudOps.DEFAULT_CLASS_COLOR_MAP.get(cls, (128, 128, 128))

            props = {
                "class_id": cls,
                "height": z,
                "rgb": {"r": color[0], "g": color[1], "b": color[2]}
            }
            geom = Point(x, y)
            features.append(geojson.Feature(geometry=geom, properties=props))

        fc = geojson.FeatureCollection(features)
        with open(output_path + ".json", "w") as f:
            geojson.dump(fc, f)

    @staticmethod
    def create_geojson_from_las_with_dbscan(las_path, eps=0.5, min_samples=10,
                                            class_color_map=None, output_geojson_path=None):
        """
        Clusters LAS point cloud per class using DBSCAN and outputs GeoJSON polygons.
        """
        if class_color_map is None:
            class_color_map = PointCloudOps.DEFAULT_CLASS_COLOR_MAP

        las = laspy.read(las_path)
        points = np.vstack((las.x, las.y, las.z)).T
        classifications = las.classification

        features = []

        for class_id in np.unique(classifications):
            class_mask = classifications == class_id
            class_points = points[class_mask]

            if len(class_points) < min_samples:
                continue

            db = DBSCAN(eps=eps, min_samples=min_samples).fit(class_points)
            labels = db.labels_
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

            for cluster_id in range(n_clusters):
                cluster_mask = labels == cluster_id
                cluster_points = class_points[cluster_mask]

                if len(cluster_points) < 3:
                    continue

                try:
                    hull = ConvexHull(cluster_points[:, :2])
                    polygon = Polygon(cluster_points[hull.vertices][:, :2])
                except Exception:
                    continue

                color = class_color_map.get(int(class_id), (255, 255, 255))
                r, g, b = color

                feature = geojson.Feature(
                    geometry=polygon,
                    properties={
                        "class_id": int(class_id),
                        "color_r": r,
                        "color_g": g,
                        "color_b": b,
                        "cluster_size": int(len(cluster_points)),
                    }
                )
                features.append(feature)

        feature_collection = geojson.FeatureCollection(features)
        feature_collection["crs"] = {
            "type": "name",
            "properties": {
                "name": "urn:ogc:def:crs:EPSG::25832"
            }
        }

        if output_geojson_path:
            with open(output_geojson_path, 'w') as f:
                geojson.dump(feature_collection, f)

        return feature_collection

    @staticmethod
    def classify_and_color(las_path, output_type, output_path):
        """
        Colors LAS file and/or outputs GeoJSON by classification.

        :param las_path: Path to LAS file.
        :param output_type: 'geojson', 'las', or 'all'.
        :param output_path: Output file path prefix.
        """
        start_time = datetime.datetime.now()

        las = laspy.read(las_path)
        if not hasattr(las, 'classification'):
            raise ValueError("LAS file has no 'classification' field.")

        classes = las.classification
        colors = np.zeros((len(classes), 3), dtype=np.uint16)

        for cls_id, rgb in PointCloudOps.DEFAULT_CLASS_COLOR_MAP.items():
            idxs = np.where(classes == cls_id)
            colors[idxs] = rgb

        if output_type in ['las', 'all']:
            las.red = colors[:, 0]
            las.green = colors[:, 1]
            las.blue = colors[:, 2]
            las.write(output_path + ".las")
            print(f"✅ Colored LAS file written to {output_path}.las")

        if output_type in ['geojson', 'all']:
            PointCloudOps.create_geojson_from_las_with_dbscan(las_path, output_geojson_path=output_path + ".json")
            print(f"✅ GeoJSON file written to {output_path}.json")

        if output_type not in ['geojson', 'las', 'all']:
            raise ValueError("output_type must be 'geojson', 'las' or 'all'")

        elapsed = datetime.datetime.now() - start_time
        print(f"Processing time: {elapsed.total_seconds():.2f} seconds")

    @staticmethod
    def plot_points_nearest_neighbors(las_path):
        """
        Plots sorted neighbor distances (2nd nearest) for LAS point cloud.
        """
        las = laspy.read(las_path)
        xyz = np.vstack((las.x, las.y, las.z)).T

        neighbors = NearestNeighbors(n_neighbors=2).fit(xyz)
        distances, _ = neighbors.kneighbors(xyz)

        distances = np.sort(distances[:, 1])
        plt.plot(distances)
        plt.title("K-distance graph")
        plt.xlabel("Points")
        plt.ylabel("Distance to 2nd neighbor")
        plt.show()

    @staticmethod
    def assign_polygon_ids(input_geojson_path, output_geojson_path=None):
        """
        Adds unique polygon IDs to a GeoJSON file.
        """
        gdf = gpd.read_file(input_geojson_path)
        gdf["polygon_id"] = range(len(gdf))

        if output_geojson_path:
            gdf.to_file(output_geojson_path, driver="GeoJSON")

        return gdf

    @staticmethod
    def generate_centroid_circles(input_geojson_path, output_geojson_path, radius=2.0):
        """
        Generates circles around polygon centroids.

        :param input_geojson_path: Input polygon GeoJSON.
        :param output_geojson_path: Output GeoJSON for centroid circles.
        :param radius: Circle radius in CRS units (e.g., meters).
        """
        gdf = gpd.read_file(input_geojson_path)
        centroids = gdf.geometry.centroid
        circle_geoms = centroids.buffer(radius)

        circle_gdf = gpd.GeoDataFrame(gdf.drop(columns="geometry"), geometry=circle_geoms, crs=gdf.crs)
        circle_gdf["polygon_id"] = range(len(circle_gdf))

        circle_gdf.to_file(output_geojson_path, driver="GeoJSON")
        print(f"✅ Saved {len(circle_gdf)} circle polygons to {output_geojson_path}")
