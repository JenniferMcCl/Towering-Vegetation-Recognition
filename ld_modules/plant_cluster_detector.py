#--------------------------------------------------------------------------------------------------------------------------------
# Name:        plant_cluster_detector
# Purpose:
#
# Author:      jennifer.mcclelland
#
# Created:     2025
# Copyright:   (c) jennifer.mcclelland 2025
#
#--------------------------------------------------------------------------------------------------------------------------------

import time
import laspy
import geojson
import json
import random

import numpy as np
import geopandas as gpd
from shapely.geometry import mapping, MultiPoint
from shapely import concave_hull

# Clustering methods
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
import hdbscan

import os
import glob
from ld_modules.point_cloud_ops import PointCloudOps
from joblib import Parallel, delayed

class PlantClusterDetector:
    """
    A toolset for detecting plant clusters in LiDAR (LAS) data,
    writing clustered outputs to LAS or GeoJSON, and filtering polygons.
    """

    @staticmethod
    def detect_plant_clusters_with_dbscan(
            las_path,
            output_path,
            eps=0.7,
            min_samples=70,
            use_height=False,
            all_classes=True,
            create_geojson=False,
            filter_height=True,
            concav_hull=True,
            epsg="25832",
            use_hdbscan=False,
            min_cluster_size=50):
        """
        Detects vegetation clusters in LAS point cloud using DBSCAN or HDBSCAN.

        :param las_path: Path to input LAS file.
        :param output_path: Output file path without extension.
        :param eps: DBSCAN epsilon parameter (distance threshold).
        :param min_samples: Minimum samples per cluster (DBSCAN).
        :param use_height: Use 3D coordinates (X, Y, Z) or only X, Y.
        :param all_classes: If False, only vegetation classes [3, 4, 5] are used.
        :param cluster_las: If True, outputs colored LAS file instead of GeoJSON.
        :param filter_height: Filters out points below 0.5m or above 100m.
        :param concav_hull: Use concave hulls in GeoJSON output.
        :param epsg: EPSG code for output CRS.
        :param use_hdbscan: Use HDBSCAN instead of DBSCAN.
        :param min_cluster_size: Minimum cluster size (HDBSCAN).
        """
        # Measure processing time
        start_time = time.time()

        las = laspy.read(las_path)
        points = np.vstack((las.x, las.y, las.z)).T
        classifications = las.classification
        original_indices = np.arange(len(points))

        mask = np.ones(len(points), dtype=bool)
        if not all_classes:
            mask &= np.isin(classifications, [3, 4, 5])
        if filter_height:
            mask &= (points[:, 2] > 0.3) & (points[:, 2] < 100.0)

        filtered_points = points[mask]
        filtered_indices = original_indices[mask]

        xyz = filtered_points if use_height else filtered_points[:, :2]

        if use_hdbscan:
            clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples)
            labels = clusterer.fit_predict(xyz)
        else:
            db = DBSCAN(eps=eps, min_samples=min_samples)
            labels = db.fit_predict(xyz)

        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        print(f"Detected {n_clusters} clusters (excluding noise)")

        PlantClusterDetector._write_clustered_las(
            las=las,
            filtered_indices=filtered_indices,
            labels=labels,
            output_path=output_path
        )
        if create_geojson:
            PlantClusterDetector._write_clusters_to_geojson(
                filtered_points=filtered_points,
                labels=labels,
                concav_hull=concav_hull,
                epsg=epsg,
                output_path=output_path
            )

        end_time = time.time()
        elapsed_time = end_time - start_time

        print(f"Processing time: {elapsed_time:.2f} seconds")

    @staticmethod
    def remove_large_and_connected_polygons(geojson_path, max_area, output_path, remove_connected=False):
        """
        Removes polygons larger than max_area.
        If remove_connected=True, also removes polygons touching or within large polygons.
        """
        gdf = gpd.read_file(geojson_path)
        large_polygons = gdf[gdf.geometry.area > max_area]
        print(f"Found {len(large_polygons)} large polygons.")

        if remove_connected and not large_polygons.empty:
            large_union = large_polygons.unary_union
            mask_connected = gdf.geometry.apply(
                lambda geom: geom.touches(large_union) or geom.within(large_union)
            )
            filtered_gdf = gdf[~((gdf.geometry.area > max_area) | mask_connected)]
            print(f"Removed {mask_connected.sum()} connected polygons.")
        else:
            filtered_gdf = gdf[gdf.geometry.area <= max_area]

        print(f"Total polygons retained: {len(filtered_gdf)}")
        filtered_gdf.to_file(output_path, driver='GeoJSON')
        print(f"Filtered GeoJSON saved to {output_path}")

    @staticmethod
    def _write_clusters_to_geojson(filtered_points, labels, concav_hull, epsg, output_path):
        """
        Writes clustered points as polygon GeoJSON (convex/concave hull).
        """
        features = []
        for cluster_id in set(labels):
            if cluster_id == -1:
                continue
            cluster_points = filtered_points[labels == cluster_id]
            coords_2d = cluster_points[:, :2]

            geom = (
                concave_hull(MultiPoint(coords_2d), ratio=0.1)
                if concav_hull
                else MultiPoint(coords_2d).convex_hull
            )

            if geom.geom_type == "Polygon":
                polygon = mapping(geom)
                features.append(geojson.Feature(
                    geometry=polygon,
                    properties={
                        "cluster_id": int(cluster_id),
                        "point_count": int(len(cluster_points))
                    }
                ))

        fc = geojson.FeatureCollection(features)
        fc["crs"] = {
            "type": "name",
            "properties": {
                "name": f"urn:ogc:def:crs:EPSG::{epsg}"
            }
        }

        with open(output_path + ".geojson", "w") as f:
            json.dump(fc, f)
        print(f"✅ Saved GeoJSON to: {output_path}.geojson")

    @staticmethod
    def _write_clustered_las(las, filtered_indices, labels, output_path):
        """
        Writes clustered LAS file with per-cluster RGB coloring.
        """
        max_label = labels.max()
        color_map = PlantClusterDetector._generate_distinct_colors(max_label + 1)
        rgb = np.zeros((len(las.points), 3), dtype=np.uint16)

        for label in range(max_label + 1):
            color = color_map[label]
            cluster_mask = labels == label
            cluster_indices = filtered_indices[cluster_mask]
            rgb[cluster_indices] = color

        las.red, las.green, las.blue = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        las.write(output_path + ".las")
        print(f"Saved clustered LAS file to {output_path}.las")

    @staticmethod
    def _generate_distinct_colors(n):
        """
        Generates n distinct RGB colors as uint16.
        """
        random.seed(42)
        return [
            (random.randint(0, 65535), random.randint(0, 65535), random.randint(0, 65535))
            for _ in range(n)
        ]

    @staticmethod
    def filter_and_get_neighbors(coords, k=2, max_distance=5.0):
        """
        Filters out points without a close neighbor and returns recalculated neighbors.

        :param coords: (n_points, 2) array of coordinates.
        :param k: Number of neighbors (including self).
        :param max_distance: Maximum distance to retain a neighbor.
        :return: filtered_coords, neighbor_distances, neighbor_indices
        """
        nbrs = NearestNeighbors(n_neighbors=k).fit(coords)
        distances, _ = nbrs.kneighbors(coords)

        mask = np.any(distances[:, 1:] <= max_distance, axis=1)
        filtered_coords = coords[mask]
        print(f"Retained {len(filtered_coords)} of {len(coords)} points with ≤ {max_distance}m neighbor distance")

        new_nbrs = NearestNeighbors(n_neighbors=k).fit(filtered_coords)
        new_distances, new_indices = new_nbrs.kneighbors(filtered_coords)

        return filtered_coords, new_distances, new_indices

    @staticmethod
    def cluster_all_by_class(input_path, output_path, parallel=True):

        os.makedirs(output_path, exist_ok=True)

        laz_files = sorted(
            glob.glob(os.path.join(input_path, "*.laz")) +
            glob.glob(os.path.join(input_path, "*.las"))
        )

        if not laz_files:
            print("No LAZ/LAS files found.")
            return

        if parallel:
            n_jobs = 16
            print(f"Running in parallel mode with {n_jobs} workers.")
            Parallel(n_jobs=n_jobs)(
                delayed(PlantClusterDetector.cluster_by_class)(p, output_path) for p in laz_files
            )
        else:
            print("Running in sequential mode.")
            for las_path in laz_files:
                PlantClusterDetector.cluster_by_class(las_path, output_path)

    @staticmethod
    def cluster_by_class(las_path, output_path):
        base_name = os.path.splitext(os.path.basename(las_path))[0].append("_classified")
        output_path = os.path.join(output_path, base_name)
        try:
            PointCloudOps.classify_and_color(las_path, "laz", output_path)
            print(f"[OK] {base_name}")
        except Exception as e:
            print(f"[ERROR] {base_name}: {e}")


