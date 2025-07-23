import laspy
import numpy as np
import geopandas as gpd
import geojson
import json
import random
from shapely.geometry import MultiPoint, mapping
from shapely import concave_hull
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
import hdbscan
from scipy.interpolate import RegularGridInterpolator, griddata
import matplotlib.pyplot as plt
import time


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
        print(f"✅ Detected {n_clusters} clusters (excluding noise)")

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

        print(f"⏱️ Processing time: {elapsed_time:.2f} seconds")

    @staticmethod
    def create_normalized_las(old_las_path, new_las_path):
        """
        Generates a normalized LAS file (ground height subtracted).
        Visualizes DEM for inspection.
        """
        las = laspy.read(old_las_path)
        ground_mask = las.classification == 2
        x, y, z = las.x[ground_mask], las.y[ground_mask], las.z[ground_mask]

        grid_x, grid_y = np.meshgrid(
            np.linspace(x.min(), x.max(), 1000),
            np.linspace(y.min(), y.max(), 1000)
        )

        dem = griddata(
            points=np.column_stack((x, y)),
            values=z,
            xi=(grid_x, grid_y),
            method='linear'
        )

        plt.imshow(dem, extent=(x.min(), x.max(), y.min(), y.max()), origin='lower')
        plt.colorbar(label="Elevation (m)")
        plt.title("Interpolated DEM from Ground Points")
        plt.show()

        interp = RegularGridInterpolator((grid_y[:, 0], grid_x[0, :]), dem)

        coords_xy = np.vstack((las.y, las.x)).T
        ground_z = interp(coords_xy)

        invalid = np.isnan(ground_z)
        print(f"Invalid ground_z points: {np.sum(invalid)}")
        ground_z[invalid] = 0  # Or some fallback value like minimum ground level

        las.z = las.z - ground_z

        las.write(new_las_path)
        print(f"Saved normalized LAS file to {new_las_path}")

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
    def adjust_hdbscan_params(original_min_cluster_size, original_min_samples,
                              original_voxel_size, new_voxel_size):
        """
        Scale HDBSCAN parameters inversely with voxel size increase.

        Parameters:
            original_min_cluster_size (int): Baseline min_cluster_size.
            original_min_samples (int): Baseline min_samples.
            original_voxel_size (float): Original voxel size (meters).
            new_voxel_size (float): New voxel size (meters).

        Returns:
            (int, int): Adjusted min_cluster_size, min_samples.
        """
        voxel_scale_factor = (new_voxel_size / original_voxel_size) ** 3  # 3D density scaling

        # Parameters should shrink as density drops
        scaling_factor = 1 / voxel_scale_factor

        # Avoid shrinking too small
        min_factor = 0.1  # Tune this safeguard as needed
        scaling_factor = max(scaling_factor, min_factor)

        new_min_cluster_size = max(2, int(original_min_cluster_size * scaling_factor))
        new_min_samples = max(2, int(original_min_samples * scaling_factor))

        return new_min_cluster_size, new_min_samples


