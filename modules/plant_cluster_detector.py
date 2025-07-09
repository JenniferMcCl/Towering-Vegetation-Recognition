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

class PlantClusterDetector:

    @staticmethod
    def angle_between_vectors_deg(v1, v2):
        """Compute the smallest angle between two normalized 2D vectors in degrees, ignoring direction."""
        dot = np.clip(np.dot(v1, v2), -1.0, 1.0)
        angle = math.acos(dot)
        angle_deg = np.degrees(angle)
        return min(angle_deg, 180 - angle_deg)

    @staticmethod
    def get_shortest_dist(j, distance_cache, length, center, direction, group):
        # Compute line_j
        half_len_j = length / 2
        line_j = LineString([
            center - direction * half_len_j,
            center + direction * half_len_j
        ])

        # Check distance to each line in current group
        min_dist = float("inf")
        for gid in group:
            if j in distance_cache[gid]:
                dist = distance_cache[gid]
            else:
                half_len_gid = length[gid] / 2
                line_gid = LineString([
                    center[gid] - direction[gid] * half_len_gid,
                    center[gid] + direction[gid] * half_len_gid
                ])
                dist = min(line_j.distance(line_gid), line_gid.distance(line_j))
                distance_cache[gid] = dist

            min_dist = min(min_dist, dist)

        return min_dist, distance_cache

    @staticmethod
    def group_lines_by_angle_and_distance(centers, directions, lengths, max_angle_diff=5.0, max_dist=5.0):
        n = len(centers)
        groups = []
        visited = set()

        distance_cache = defaultdict(dict)

        for i in range(n):
            if i in visited:
                continue
            group = [i]
            visited.add(i)

            print(f"\nGroup {len(groups)} starting from polygon {i}")

            for j in range(n):
                if j == i or j in visited:
                    continue

                angle_diff = PlantClusterDetector.angle_between_vectors_deg(directions[i], directions[j])
                if angle_diff > max_angle_diff:
                    continue

                # Build line_j once
                if j not in distance_cache:
                    distance_cache[j] = {}

                min_dist, distance_cache = PlantClusterDetector.get_shortest_dist(j, distance_cache[j], lengths[j], centers[j], directions[j], group)

                if min_dist <= max_dist:
                    group.append(j)
                    visited.add(j)

            groups.append(group)
            print(f"→ Final group size: {len(group)}")

        # Create a labels array
        labels = -np.ones(n, dtype=int)
        for group_id, group in enumerate(groups):
            for idx in group:
                labels[idx] = group_id

        return labels

    @staticmethod
    def is_ratio_suitable(poly, width, length, alpha):
        elongation_ratio = length / width if width > 0 else 0
        area = poly.area
        bbox_area = length * width
        min_required_ratio = alpha * (bbox_area / area)
        return elongation_ratio < min_required_ratio

    @staticmethod
    def get_single_lines(line_id, lengths, centers, directions):
        line_length = lengths[line_id]
        mean_center = centers[line_id]
        mean_dir = directions[line_id]

        p1 = mean_center - mean_dir * line_length / 2
        p2 = mean_center + mean_dir * line_length / 2

        line_geom = LineString([tuple(p1), tuple(p2)])
        point_geom = Point(tuple(mean_center))
        line_features = {
            "type": "Feature",
            "geometry": json.loads(gpd.GeoSeries([line_geom]).to_json())["features"][0]["geometry"],
            "properties": {
                "line_id": int(line_id),
                "type": "mean_line"
            }
        }

        point_features = {
            "type": "Feature",
            "geometry": json.loads(gpd.GeoSeries([point_geom]).to_json())["features"][0]["geometry"],
            "properties": {
                "line_id": int(line_id),
                "type": "center_point"
            }
        }
        return line_features, point_features

    @staticmethod
    def get_merged_lines(line_id, labels, lengths, centers, directions):

        idxs = np.where(labels == line_id)[0]
        cluster_centers = centers[idxs]
        cluster_dirs = directions[idxs]

        cluster_lengths = lengths[idxs]

        # Compute average direction and normalize
        mean_dir = cluster_dirs.mean(axis=0)
        mean_dir /= np.linalg.norm(mean_dir)

        # Collect projected start and end points
        projections = []
        for center, length in zip(cluster_centers, cluster_lengths):
            half_len = length / 2
            start = center - mean_dir * half_len
            end = center + mean_dir * half_len
            projections.append((start, np.dot(start, mean_dir)))
            projections.append((end, np.dot(end, mean_dir)))

        # Sort projections by scalar projection
        projections.sort(key=lambda tup: tup[1])
        p1 = projections[0][0]
        p2 = projections[-1][0]

        # Create geometry
        line_geom = LineString([tuple(p1), tuple(p2)])
        point_geom = Point(tuple((p1 + p2) / 2))  # new center point

        # Add to features
        line_features = {
            "type": "Feature",
            "geometry": json.loads(gpd.GeoSeries([line_geom]).to_json())["features"][0]["geometry"],
            "properties": {
                "line_id": int(line_id),
                "type": "merged_line",
                "members": idxs.tolist()
            }
        }

        point_features = {
            "type": "Feature",
            "geometry": json.loads(gpd.GeoSeries([point_geom]).to_json())["features"][0]["geometry"],
            "properties": {
                "line_id": int(line_id),
                "type": "line_center"
            }
        }
        return line_features, point_features

    @staticmethod
    def get_elongated_polygons(geojson_path):
        gdf = gpd.read_file(geojson_path)

        line_polygons = []
        centers = []
        directions = []
        lengths = []

        for poly in gdf.geometry:
            if poly.geom_type != "Polygon":
                continue

            coords = np.array(poly.exterior.coords)
            center = poly.centroid
            coords_centered = coords - coords.mean(axis=0)

            pca = PCA(n_components=2)
            pca.fit(coords_centered)

            # Length and width (standard deviations * 2 for approx. extent)
            length = 2 * np.sqrt(pca.explained_variance_[0])
            width = 2 * np.sqrt(pca.explained_variance_[1])

            if not PlantClusterDetector.is_ratio_suitable(poly, width, length,2.5):
                continue

            orientation = pca.components_[0]
            projected = coords @ orientation
            length_along_major_axis = projected.max() - projected.min()

            centers.append([center.x, center.y])
            directions.append(orientation / np.linalg.norm(orientation))
            line_polygons.append(poly)
            lengths.append(length_along_major_axis)

        return line_polygons, np.array(centers), np.array(directions), lengths

    @staticmethod
    def create_json_from_features(line_features, point_features, output_path):
        feature_collection = {
            "type": "FeatureCollection",
            "features": line_features + point_features,
            "crs": {
                "type": "name",
                "properties": {
                    "name": "urn:ogc:def:crs:EPSG::25832"
                }
            }
        }

        with open(output_path, "w") as f:
            json.dump(feature_collection, f)

        print(f"Saved {len(line_features)} lines and {len(point_features)} points to {output_path}")

    @staticmethod
    def detect_oriented_lines_from_polygons(
            geojson_path,
            output_path="plant_row_lines.geojson",
            output_path_m="plant_row_lines_m.geojson",
            max_angle_diff=5.0,  # in degrees
            max_dist=5.0,  # in meters
    ):
        line_polygons, centers, directions, lengths = PlantClusterDetector.get_elongated_polygons(geojson_path)

        if len(centers) == 0:
            print("No elongated polygons found.")
            return
        print(f"{len(line_polygons)} elongated polygons found.")

        line_features = []
        point_features = []

        labels = np.arange(len(centers))
        for line_id in labels:
            line_feature, point_feature = PlantClusterDetector.get_single_lines(line_id, lengths, centers, directions)
            line_features.append(line_feature)
            point_features.append(point_feature)

        PlantClusterDetector.create_json_from_features(line_features, point_features, output_path)

        line_features = []
        point_features = []

        labels = PlantClusterDetector.group_lines_by_angle_and_distance(
            centers, directions, lengths,
            max_angle_diff=max_angle_diff,
            max_dist=max_dist,
        )
        unique_labels = set(labels)
        print(f"Detected {len(unique_labels) - (1 if -1 in labels else 0)} line groups")

        for line_id in unique_labels:
            line_feature, point_feature = PlantClusterDetector.get_merged_lines(line_id, unique_labels, lengths,
                                                                                  centers, directions)
            line_features.append(line_feature)
            point_features.append(point_feature)

        PlantClusterDetector.create_json_from_features(line_features, point_features, output_path_m)

    # Functions for hough transform. Does not work well

    @staticmethod
    def detect_plant_rows_with_hough(geojson_path):
        # Load GeoJSON
        gdf = gpd.read_file(geojson_path)
        centroids = gdf.geometry.centroid
        xy = np.array([[pt.x, pt.y] for pt in centroids])

        img, x_range, y_range = PlantClusterDetector.raster_to_bin_img(xy)

        # Smooth the binary image
        smoothed = gaussian_filter(img, sigma=1.2)  # try sigma between 1.0 and 2.0
        thresholded = (smoothed > 0.1).astype(np.uint8)
        theta = np.linspace(-np.pi / 2, np.pi / 2, 720)

        # Apply Hough transform
        hspace, angles, dists = hough_line(thresholded)

        accumulator_threshold = 3
        _, angle_peaks, dist_peaks = hough_line_peaks(hspace, angles, dists, threshold=accumulator_threshold)

        lines_geojson_path = geojson_path.replace(".geojson", "") + "_lines.geojson"
        lines_geojson_path_t = geojson_path.replace(".geojson", "") + "_lines_trim.geojson"
        PlantClusterDetector.hough_lines_to_geojson(img, angle_peaks, dist_peaks, x_range, y_range, lines_geojson_path)
        PlantClusterDetector.trim_hough_lines_by_centroids(img, angle_peaks, dist_peaks, x_range, y_range, centroids, 0.5, lines_geojson_path_t)

        # Plot detected lines
        fig, ax = plt.subplots()
        ax.imshow(img, cmap='gray')
        for angle, dist in zip(angle_peaks, dist_peaks):
            y0 = (dist - 0 * np.cos(angle)) / np.sin(angle)
            y1 = (dist - img.shape[1] * np.cos(angle)) / np.sin(angle)
            ax.plot((0, img.shape[1]), (y0, y1), '-r')
        plt.title("Detected cultivated rows")
        #plt.show()

    @staticmethod
    def img_to_real_coords(x, y, x_range, y_range, img_shape):
        height, width = img_shape
        x_real = x_range[0] + x / width * (x_range[1] - x_range[0])
        y_real = y_range[1] - y / height * (y_range[1] - y_range[0])  # Invert Y-axis
        return (x_real, y_real)

    @staticmethod
    def real_to_img_coords(x, y, x_range, y_range, img_shape):
        x_min, x_max = x_range
        y_min, y_max = y_range
        height, width = img_shape
        x_img = (x - x_min) / (x_max - x_min) * (width - 1)
        y_img = (y_max - y) / (y_max - y_min) * (height - 1)  # invert Y
        return (x_img, y_img)

    @staticmethod
    def raster_to_bin_img(xy_points):
        # Rasterize to binary image (optional, but good for hough)
        img_size = 1000
        x_min, x_max = xy_points[:, 0].min(), xy_points[:, 0].max()
        y_min, y_max = xy_points[:, 1].min(), xy_points[:, 1].max()
        scale_x = (xy_points[:, 0] - x_min) / (x_max - x_min) * (img_size - 1)
        scale_y = (y_max - xy_points[:, 1]) / (y_max - y_min) * (img_size - 1)

        scale_x = np.clip(scale_x.astype(int), 0, img_size - 1)
        scale_y = np.clip(scale_y.astype(int), 0, img_size - 1)

        img = np.zeros((img_size, img_size))
        img[scale_y.astype(int), scale_x.astype(int)] = 1
        return img, (x_min, x_max), (y_min, y_max)

    @staticmethod
    def hough_lines_to_geojson(img, angle_peaks, dist_peaks, x_range, y_range, output_path):

        height, width = img.shape
        features = []

        for angle, dist in zip(angle_peaks, dist_peaks):
            # 2. Compute two points on the line in image coordinates
            x0, x1 = 0, width
            y0 = (dist - x0 * np.cos(angle)) / np.sin(angle)
            y1 = (dist - x1 * np.cos(angle)) / np.sin(angle)

            # 3. Filter lines that fall outside image
            if not (0 <= y0 < height or 0 <= y1 < height):
                continue

            p1 = PlantClusterDetector.img_to_real_coords(x0, y0, x_range, y_range, img.shape)
            p2 = PlantClusterDetector.img_to_real_coords(x1, y1, x_range, y_range, img.shape)

            feature = geojson.Feature(
                geometry=geojson.LineString([list(p1), list(p2)]),
                properties={"angle_deg": float(np.degrees(angle)), "distance": float(dist)}
            )
            features.append(feature)

        fc = geojson.FeatureCollection(features)

        # 5. Optionally add CRS
        fc_with_crs = {
            **fc,
            "crs": {
                "type": "name",
                "properties": {
                    "name": "urn:ogc:def:crs:EPSG::25832"  # or whatever your CRS is
                }
            }
        }

        with open(output_path, "w") as f:
            geojson.dump(fc_with_crs, f)

        print(f"✅ Saved {len(features)} lines to {output_path}")

    @staticmethod
    def trim_hough_lines_by_centroids(img, angle_peaks, dist_peaks, x_range, y_range, centroids, tolerance=1.0,
                                      output_path="trimmed_lines.geojson"):
        features = []
        height, width = img.shape

        centroid_img = np.array([PlantClusterDetector.real_to_img_coords(p.x, p.y, x_range, y_range, img.shape) for p in centroids])
        features = []

        for i, (angle, dist) in enumerate(zip(angle_peaks, dist_peaks)):
            dx = np.cos(angle)
            dy = np.sin(angle)

            # 2. Compute two points on the line in image coordinates
            x0, x1 = 0, width
            y0 = (dist - x0 * np.cos(angle)) / np.sin(angle)
            y1 = (dist - x1 * np.cos(angle)) / np.sin(angle)

            # 3. Filter lines that fall outside image
            if not (0 <= y0 < height or 0 <= y1 < height):
                continue

            projections = []
            for x, y in centroid_img:

                d = x * dx + y * dy - dist
                if abs(d) < tolerance:
                    proj_len = x * dx + y * dy
                    projections.append((proj_len, (x, y)))

            print(f"Line {i}: angle={np.degrees(angle):.2f}°, dist={dist:.2f} → matches={len(projections)}")
            if len(projections) >= 2:
                projections.sort()
                p1_img = projections[0][1]
                p2_img = projections[-1][1]

                p1 = PlantClusterDetector.img_to_real_coords(p1_img[0], p1_img[1], x_range, y_range, img.shape)
                p2 = PlantClusterDetector.img_to_real_coords(p2_img[0], p2_img[1], x_range, y_range, img.shape)

                feature = geojson.Feature(
                    geometry=geojson.LineString([list(p1), list(p2)]),
                    properties={
                        "angle_deg": float(np.degrees(angle)),
                        "distance": float(dist),
                        "point_count": len(projections),
                        "trimmed": True
                    }
                )
                features.append(feature)

        fc = geojson.FeatureCollection(features)
        fc_with_crs = {
            **fc,
            "crs": {
                "type": "name",
                "properties": {
                    "name": "urn:ogc:def:crs:EPSG::25832"
                }
            }
        }

        with open(output_path, "w") as f:
            geojson.dump(fc_with_crs, f)

        print(f"Trimmed {len(features)} lines and saved to {output_path}")

    @staticmethod
    def analyze_centroid_structure_pca(centroids, k=5, explained_variance_threshold=0.85):
        """
        Detects linear structures (e.g., rows) by applying PCA to k-nearest neighbors
        of each centroid and checking if the first principal component dominates.

        Returns: list of numpy arrays, each representing a group of aligned centroids.
        """
        centroids = np.array(centroids)
        retained = []

        # Fit nearest neighbors
        nn = NearestNeighbors(n_neighbors=k + 1)  # +1 to exclude self
        nn.fit(centroids)
        distances, indices = nn.kneighbors(centroids)

        for i in range(len(centroids)):
            neighbor_idxs = indices[i][1:]  # skip self
            neighbor_points = centroids[neighbor_idxs]
            diffs = neighbor_points - centroids[i]  # vectors to neighbors

            # Center the diffs
            pca = PCA(n_components=2)
            pca.fit(diffs)

            if pca.explained_variance_ratio_[0] >= explained_variance_threshold:
                retained.append(neighbor_points)

        return retained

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
    def detect_linear_rows_from_centroids(centroid_geojson_path, output_geojson_path, k=5, linearity_threshold=0.9,
                                          epsg="25832"):
        """
        Detect plant rows by analyzing the local PCA orientation of centroid points.
        Keeps only centroids whose neighbors form a strongly linear configuration.
        """
        # 1. Load the GeoJSON
        gdf = gpd.read_file(centroid_geojson_path)
        gdf = gdf.to_crs(epsg=epsg)

        # 2. Compute centroids from polygons if not already points
        if gdf.geometry.iloc[0].geom_type != "Point":
            gdf["geometry"] = gdf.geometry.centroid

        coords = np.array([[geom.x, geom.y] for geom in gdf.geometry])
        coords, distances, indices = PlantClusterDetector.filter_and_get_neighbors(coords, k + 1, 4.0)

        retained_indices = []

        # 4. Analyze linearity via PCA
        for i, neighbor_idxs in enumerate(indices):
            neighborhood = coords[neighbor_idxs[1:]]  # skip self
            pca = PCA(n_components=2)
            pca.fit(neighborhood)

            # Check how much variance is explained by first component
            if pca.explained_variance_ratio_[0] >= linearity_threshold:
                retained_indices.append(i)

        print(f"Retained {len(retained_indices)} out of {len(coords)} points as likely part of rows")

        # 5. Create new GeoDataFrame
        retained_gdf = gdf.iloc[retained_indices].copy()
        retained_gdf["row_id"] = range(1, len(retained_gdf) + 1)

        # 6. Save to GeoJSON
        retained_gdf.to_file(output_geojson_path, driver="GeoJSON")
        print(f"Saved row-like centroid points to {output_geojson_path}")

    @staticmethod
    def detect_plant_clusters_with_dbscan(
        las_path,
        eps=0.7,
        min_samples=70,
        use_height=False,
        all_classes=True,
        cluster_las=False,
        filter_height=True,
        concav_hull=True,
        epsg="25832",
        output_path="plant_clusters",
        use_hdbscan=True,
        min_cluster_size=50
    ):
        # Load LAS
        las = laspy.read(las_path)
        points = np.vstack((las.x, las.y, las.z)).T
        classifications = las.classification
        original_indices = np.arange(len(points))  # Full index

        heights = points[:, 2]
        unique, counts = np.unique(heights, return_counts=True)

        counts = dict(zip(unique, counts))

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


