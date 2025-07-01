import open3d as o3d
import laspy
import numpy as np
import matplotlib.pyplot as plt
import geojson
from shapely.geometry import Point,  MultiPoint, Polygon, mapping
import datetime
from sklearn.neighbors import KDTree, NearestNeighbors
from sklearn.cluster import DBSCAN
from shapely.geometry import Polygon
from scipy.spatial import ConvexHull
from shapely import concave_hull
from collections import deque
import uuid
import json


class PointCloudOps:

    # You can change these color mappings later
    DEFAULT_CLASS_COLOR_MAP = {
        0: (200, 200, 255),  # Power lines (light blue)
        1: (255, 0, 255),  # Other or Bridges (magenta)
        2: (150, 75, 0),  # Ground (brown)
        3: (100, 200, 100),  # Vegetation low (greenish)
        4: (50, 150, 50),  # Vegetation medium (darker green)
        5: (0, 100, 0),  # Vegetation high (deep green)
        6: (128, 128, 128),  # Buildings (gray)
        7: (255, 165, 0),  # Objects over ground (orange)
        8: (0, 0, 255),  # Water (blue)
        9: (255, 255, 0),  # Bridges or other (yellow)
    }

    @staticmethod
    def view_pointcloud():
        print("Load a ply point cloud, print it, and render it")

        sample_ply_data = o3d.data.PLYPointCloud()
        pcd = o3d.io.read_point_cloud(sample_ply_data.path)

        o3d.visualization.draw_geometries([pcd],
                                          zoom=0.3412,
                                          front=[0.4257, -0.2125, -0.8795],
                                          lookat=[2.6172, 2.0475, 1.532],
                                          up=[-0.0694, -0.9768, 0.2024])

    @staticmethod
    def display_point_cloud(data_path, debug_path, show_classes=True, class_column="segment_id"):

        las = laspy.read(data_path)

        points = np.vstack((las.x, las.y, las.z)).T

        # Color logic (same as yours)
        if hasattr(las, 'red') and hasattr(las, 'green') and hasattr(las, 'blue'):
            colors_raw = np.vstack((las.red, las.green, las.blue)).T.astype(np.float32)
            max_val = np.max(colors_raw)
            divisor = 65535.0 if max_val > 255 else 255.0
            colors_scaled = np.clip(colors_raw / divisor, 0.0, 1.0)
        else:
            print("⚠️ LAS file contains no RGB information. Assigning default gray.")
            colors_scaled = np.ones_like(points) * 0.5

        if show_classes and hasattr(las, "segment_id") or hasattr(las, "classification"):

            seg_ids = las.segment_id if class_column == "segment_id" else las.classification
            unique_ids = np.unique(seg_ids)

            cmap = plt.get_cmap('tab20')
            id_to_color = {uid: cmap(i % 20)[:3] for i, uid in enumerate(unique_ids)}
            colors_scaled = np.array([id_to_color[sid] for sid in seg_ids])

        valid_mask = ~np.all(points == 0.0, axis=1)
        points = points[valid_mask]
        colors_scaled = colors_scaled[valid_mask]

        # Print some stats
        print(f"Point cloud has {len(points)} points")
        print(f"Color min/max: {colors_scaled.min(axis=0)} / {colors_scaled.max(axis=0)}")

        print("X:", points[:, 0].min(), "→", points[:, 0].max())
        print("Y:", points[:, 1].min(), "→", points[:, 1].max())
        print("Z:", points[:, 2].min(), "→", points[:, 2].max())

        # Open3D PointCloud
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors_scaled)

        # Try this to check Point cloud with Cloud Compare
        o3d.io.write_point_cloud(debug_path, pcd)

        # Coordinate frame
        #axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=50)

        # Visualizer
        vis = o3d.visualization.Visualizer()
        vis.create_window(width=1000, height=700)
        vis.add_geometry(pcd)
        #vis.add_geometry(axis)

        # Fit camera to bounding box
        vis.get_view_control().set_lookat(pcd.get_center())
        vis.get_view_control().set_front([0, 0, -1])  # Look from above
        vis.get_view_control().set_up([0, -1, 0])
        vis.get_view_control().set_zoom(0.05)  # Tight zoom

        render = vis.get_render_option()
        render.point_size = 1
        render.background_color = np.asarray([0, 0, 0])

        vis.run()
        vis.destroy_window()

    @staticmethod
    def points_to_geojson(points, classes, output_path):
        features = []
        for i in range(points.shape[0]):
            x, y, z = points[i]
            cls = int(classes[i])
            color = PointCloudOps().DEFAULT_CLASS_COLOR_MAP.get(cls, (128, 128, 128))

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
    def create_geojson_from_las_with_dbscan(
            las_path,
            eps=0.5,
            min_samples=10,
            class_color_map=None,
            output_geojson_path=None
    ):
        # Default color map
        if class_color_map is None:
            class_color_map = {
                0: (200, 200, 255),  # Power lines (light blue)
                1: (255, 0, 255),  # Other or Bridges (magenta)
                2: (150, 75, 0),  # Ground (brown)
                3: (100, 200, 100),  # Vegetation low (greenish)
                4: (50, 150, 50),  # Vegetation medium (darker green)
                5: (0, 100, 0),  # Vegetation high (deep green)
                6: (128, 128, 128),  # Buildings (gray)
                7: (255, 165, 0),  # Objects over ground (orange)
                8: (0, 0, 255),  # Water (blue)
                9: (255, 255, 0),  # Bridges or other (yellow)
            }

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

        feature_collection_with_crs = dict(feature_collection)
        feature_collection_with_crs["crs"] = {
            "type": "name",
            "properties": {
                "name": "urn:ogc:def:crs:EPSG::25832"
            }
        }

        if output_geojson_path:
            with open(output_geojson_path, 'w') as f:
                geojson.dump(feature_collection_with_crs, f)

        return feature_collection

    @staticmethod
    def detect_plant_clusters_with_dbscan(
            las_path,
            eps=0.7,  # Radius in meters
            min_samples=70,  # Minimum points to form a cluster
            use_height=False,
            all_classes = False,
            cluster_las = True,
            filter_height = True,
            concav_hull = True,
            epsg="25832",
            output_geojson_path="plant_clusters.geojson"
    ):
        # Load LiDAR data
        las = laspy.read(las_path)
        points = np.vstack((las.x, las.y, las.z)).T
        classifications = las.classification

        if not all_classes:

            # Define the vegetation class IDs
            veg_classes = [3, 4, 5]

            # Create a boolean mask for vegetation points
            veg_mask = np.isin(classifications, veg_classes)

            # Filter points and other arrays accordingly
            points = points[veg_mask]
            veg_classes = classifications[veg_mask]

        if filter_height:
            points = points[points[:, 2] > 0.5]
            points = points[points[:, 2] < 50.0]

        xyz = points if use_height else points[:, 0:2]

        # Run DBSCAN
        db = DBSCAN(eps=eps, min_samples=min_samples)
        labels = db.fit_predict(xyz)

        features = []
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

        print(f"Detected {n_clusters} clusters (excluding noise)")

        if not cluster_las:
            for cluster_id in range(n_clusters):
                cluster_points = xyz[labels == cluster_id]

                # Create polygon (2D projection)
                if use_height:
                    coords_2d = cluster_points[:, :2]
                else:
                    coords_2d = cluster_points

                if concav_hull:
                    hull = concave_hull(MultiPoint(coords_2d), ratio=0.1)
                else:
                    hull = MultiPoint(coords_2d).convex_hull

                if hull.geom_type == "Polygon":
                    polygon_geojson = mapping(hull)
                    feature = geojson.Feature(
                        geometry=polygon_geojson,
                        properties={
                            "cluster_id": int(cluster_id),
                            "point_count": int(len(cluster_points)),
                        }
                    )
                    features.append(feature)

            # Add CRS
            fc = geojson.FeatureCollection(features)
            fc_with_crs = dict(fc)
            fc_with_crs["crs"] = {
                "type": "name",
                "properties": {
                    "name": f"urn:ogc:def:crs:EPSG::{epsg}"
                }
            }

            # Save to file
            with open(output_geojson_path, "w") as f:
                json.dump(fc_with_crs, f)

            print(f"Saved GeoJSON to {output_geojson_path}")

    @staticmethod
    def classify_and_color_las(
            las_path: str,
            output_type: str,
            output_path: str
    ):
        """
        Parameters:
            las_path (str): Path to input LAS file
            output_type (str): 'geojson' or 'las'
            output_path (str): Output file path
        """

        timeBefore = datetime.datetime.now()

        # Load LAS file
        las = laspy.read(las_path)

        if not hasattr(las, 'classification'):
            raise ValueError("LAS file has no 'classification' field.")

        points = np.vstack((las.x, las.y, las.z)).T
        classes = las.classification

        # Assign RGB colors per class
        colors = np.zeros((len(classes), 3), dtype=np.uint16)

        for cls_id, rgb in PointCloudOps().DEFAULT_CLASS_COLOR_MAP.items():
            idxs = np.where(classes == cls_id)
            colors[idxs] = rgb

        if output_type == 'las' or output_type == 'all':
            # Assign RGB colors and write new LAS
            las.red = colors[:, 0]
            las.green = colors[:, 1]
            las.blue = colors[:, 2]
            las.write(output_path + ".las")
            print(f"✅ Colored LAS file written to {output_path}.las")

        if output_type == 'geojson' or output_type == 'all':
            PointCloudOps.create_geojson_from_las_with_dbscan(las_path, output_geojson_path=output_path + ".json")
            print(f"✅ GeoJSON file written to {output_path}.json")

        if output_type!='las' and output_type!='all' and output_type!='geojson':
            raise ValueError("output_type must be 'geojson', 'las' or 'all'")

        timeAfter = datetime.datetime.now()

        timeForProcessing = timeAfter - timeBefore
        print("The time for complete processing is: %s sec" % (datetime.timedelta(
            seconds=timeForProcessing.seconds)))

    @staticmethod
    def detect_plant_nearest_neighbors(las_path):
        # Load LiDAR data
        las = laspy.read(las_path)
        xyz = np.vstack((las.x, las.y, las.z)).T

        neighbors = NearestNeighbors(n_neighbors=2)
        neighbors_fit = neighbors.fit(xyz)
        distances, indices = neighbors_fit.kneighbors(xyz)

        distances = np.sort(distances[:, 1])  # distance to 2nd nearest point
        plt.plot(distances)
        plt.title("K-distance graph")
        plt.xlabel("Points")
        plt.ylabel("Distance to 2nd neighbor")
        plt.show()
