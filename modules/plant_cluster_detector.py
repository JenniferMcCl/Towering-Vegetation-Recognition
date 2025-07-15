import laspy
import numpy as np
import geopandas as gpd
import math
from sklearn.cluster import DBSCAN
import geojson
from shapely.geometry import MultiPoint, mapping, shape, LineString, Point
import hdbscan
from shapely import concave_hull
import json
import random
from scipy.interpolate import RegularGridInterpolator
from scipy.interpolate import griddata
import matplotlib.pyplot as plt
from skimage.transform import hough_line, hough_line_peaks
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from collections import defaultdict
from typing import Dict, Tuple

class PlantClusterDetector:

    @staticmethod
    def filter_and_get_neighbors(coords, k=2, max_distance=5.0):
        """
        Filters out points without a nearby neighbor, and recalculates neighbors.

        :param coords: (n_points, 2) array of point coordinates
        :param k: number of neighbors (default 2 = self + 1 neighbor)
        :param max_distance: threshold to keep only closely spaced points
        :return: filtered_coords, new_distances, new_indices
        """
        # Initial neighbor check
        nbrs = NearestNeighbors(n_neighbors=k).fit(coords)
        distances, _ = nbrs.kneighbors(coords)

        # Mask out points with no close neighbor (ignore self-distance)
        mask = np.any(distances[:, 1:] <= max_distance, axis=1)
        filtered_coords = coords[mask]

        print(f"Retained {len(filtered_coords)} points out of {len(coords)} with ≤ {max_distance}m neighbor distance")

        # Recalculate neighbors for filtered set
        new_nbrs = NearestNeighbors(n_neighbors=k).fit(filtered_coords)
        new_distances, new_indices = new_nbrs.kneighbors(filtered_coords)

        return filtered_coords, new_distances, new_indices

    @staticmethod
    def detect_plant_clusters_with_dbscan(
        las_path,
        output_path,
        eps=0.7,
        min_samples=70,
        use_height=False,
        all_classes=True,
        cluster_las=False,
        filter_height=True,
        concav_hull=True,
        epsg="25832",
        use_hdbscan=False,
        min_cluster_size=50
    ):
        # Load LAS
        las = laspy.read(las_path)
        points = np.vstack((las.x, las.y, las.z)).T
        classifications = las.classification
        original_indices = np.arange(len(points))  # Full index

        #heights = points[:, 2]
        #unique, counts = np.unique(heights, return_counts=True)
        #counts = dict(zip(unique, counts))

        # Filter
        mask = np.ones(len(points), dtype=bool)

        if not all_classes:
            mask &= np.isin(classifications, [3, 4, 5])

        if filter_height:
            mask &= (points[:, 2] > 0.5) & (points[:, 2] < 100.0)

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
        print(f"✅ Detected {n_clusters} clusters (excluding noise)")

        if cluster_las:
            PlantClusterDetector._write_clustered_las(
                las=las,
                filtered_indices=filtered_indices,
                labels=labels,
                output_path=output_path
            )
        else:
            PlantClusterDetector._write_clusters_to_geojson(
                filtered_points=filtered_points,
                labels=labels,
                concav_hull=concav_hull,
                epsg=epsg,
                output_path=output_path
            )

    @staticmethod
    def _load_and_filter_points(las_path, all_classes, filter_height):
        las = laspy.read(las_path)
        points = np.vstack((las.x, las.y, las.z)).T
        classifications = las.classification

        original_indices = np.arange(len(las.points))
        filtered_indices = original_indices

        if not all_classes:
            veg_mask = np.isin(classifications, [3, 4, 5])
            points = points[veg_mask]
            classifications = classifications[veg_mask]
            filtered_indices = original_indices[veg_mask]

        if filter_height:
            height_mask = (points[:, 2] > 0.5) & (points[:, 2] < 50.0)
            points = points[height_mask]
            classifications = classifications[height_mask]
            filtered_indices = original_indices[height_mask]

        return las, points, classifications, original_indices, filtered_indices

    @staticmethod
    def _write_clusters_to_geojson(
            filtered_points, labels, concav_hull, epsg, output_path
    ):
        features = []
        for cluster_id in set(labels):
            if cluster_id == -1:
                continue
            cluster_points = filtered_points[labels == cluster_id]
            coords_2d = cluster_points[:, :2]

            if concav_hull:
                geom = concave_hull(MultiPoint(coords_2d), ratio=0.1)
            else:
                geom = MultiPoint(coords_2d).convex_hull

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
        max_label = labels.max()
        color_map = PlantClusterDetector._generate_distinct_colors(max_label + 1)

        rgb = np.zeros((len(las.points), 3), dtype=np.uint16)

        for label in range(max_label + 1):
            color = color_map[label]
            cluster_mask = labels == label
            cluster_indices = filtered_indices[cluster_mask]
            rgb[cluster_indices] = color

        las.red = rgb[:, 0]
        las.green = rgb[:, 1]
        las.blue = rgb[:, 2]

        las.write(output_path + ".las")
        print(f"Saved clustered LAS file to {output_path}.las")

    @staticmethod
    def _generate_distinct_colors(n):
        random.seed(42)
        return [
            (random.randint(0, 65535), random.randint(0, 65535), random.randint(0, 65535))
            for _ in range(n)
        ]

    @staticmethod
    def create_normalized_las(old_las_path, new_las_path):

        # Load LAS
        las = laspy.read(old_las_path)

        # Filter ground points
        ground_mask = las.classification == 2

        x = las.x[ground_mask]
        y = las.y[ground_mask]
        z = las.z[ground_mask]

        # Create interpolation grid
        grid_x, grid_y = np.meshgrid(
            np.linspace(np.min(x), np.max(x), 1000),
            np.linspace(np.min(y), np.max(y), 1000)
        )

        # Correct usage: Pass (N, 2) array of coordinates
        dem = griddata(
            points=np.column_stack((x, y)),  # shape (N, 2)
            values=z,  # shape (N,)
            xi=(grid_x, grid_y),  # grid of target coords
            method='linear'  # or 'cubic', 'nearest'
        )

        plt.imshow(dem, extent=(x.min(), x.max(), y.min(), y.max()), origin='lower')
        plt.colorbar(label="Elevation (m)")
        plt.title("Interpolated DEM from Ground Points")
        plt.show()

        # Create interpolator
        interp = RegularGridInterpolator((grid_y[:, 0], grid_x[0, :]), dem)

        # Normalize heights
        coords_xy = np.vstack((las.y, las.x)).T  # Y first, then X for grid
        ground_z = interp(coords_xy)
        las.z = las.z - ground_z
        las.write(new_las_path)
        print(f"Saved clustered LAS file to {new_las_path}")

    @staticmethod
    def remove_large_and_connected_polygons(geojson_path, max_area, output_path, remove_connected=False):
        """
        Removes polygons larger than max_area (m²).
        If remove_connected=True, also removes polygons that touch or are within large polygons.
        """
        gdf = gpd.read_file(geojson_path)

        # Identify large polygons
        large_polygons = gdf[gdf.geometry.area > max_area]
        print(f"Found {len(large_polygons)} large polygons.")

        if remove_connected and not large_polygons.empty:
            # Create a unary union of large polygons for efficient spatial checks
            large_union = large_polygons.unary_union

            # Mark polygons touching or inside large polygons
            mask_connected = gdf.geometry.apply(
                lambda geom: geom.touches(large_union) or geom.within(large_union)
            )

            # Remove both large and connected polygons
            filtered_gdf = gdf[~((gdf.geometry.area > max_area) | mask_connected)]
            print(f"Removed {mask_connected.sum()} connected polygons.")
        else:
            # Only remove large polygons
            filtered_gdf = gdf[gdf.geometry.area <= max_area]

        print(f"Total polygons retained: {len(filtered_gdf)}")

        # Save result
        filtered_gdf.to_file(output_path, driver='GeoJSON')
        print(f"Filtered GeoJSON saved to {output_path}")

