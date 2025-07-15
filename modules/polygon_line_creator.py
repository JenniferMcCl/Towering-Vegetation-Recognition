import numpy as np
import geopandas as gpd
import math
from shapely.geometry import  LineString, Point
import json
from sklearn.decomposition import PCA

class PolygonLineCreator:

    @staticmethod
    def detect_oriented_lines_from_polygons(
            geojson_path,
            output_path="plant_row_lines.geojson",
            output_path_m="plant_row_lines_m.geojson",
            max_angle_diff=5.0,  # in degrees
            max_perp_diff=5.0,  # in meters
            max_dist=5.0,  # in meters
            alpha=1.5,
            min_length=0.0,
            line_single=True,
            line_merged=True
    ):
        line_polygons, centers, directions, lengths = PolygonLineCreator.get_elongated_polygons(geojson_path, alpha,
                                                                                                min_length)

        if len(centers) == 0:
            print("No elongated polygons found.")
            return
        print(f"{len(line_polygons)} elongated polygons found.")

        if line_single:
            line_features = []
            point_features = []

            labels = np.arange(len(centers))
            for line_id in labels:
                line_feature, point_feature = PolygonLineCreator.get_single_lines(line_id, lengths, centers, directions)
                line_features.append(line_feature)
                point_features.append(point_feature)

            PolygonLineCreator.create_json_from_features(line_features, point_features, output_path)

        if line_merged:
            line_features = []
            point_features = []

            labels = PolygonLineCreator.group_lines_by_angle_and_perpendicular_distance(
                centers, directions, max_angle_diff=max_angle_diff,
                max_perp_dist=max_perp_diff,
                max_dist=max_dist
            )

            unique_labels = set(labels)
            print(f"Detected {len(unique_labels) - (1 if -1 in labels else 0)} line groups")

            for line_id in unique_labels:
                if line_id == -1:
                    continue
                line_feature, point_feature = PolygonLineCreator.get_merged_lines(line_id, labels, lengths,
                                                                                  centers, directions)

                if line_feature is None:
                    continue

                line_features.append(line_feature)
                point_features.append(point_feature)

            PolygonLineCreator.create_json_from_features(line_features, point_features, output_path_m)

    @staticmethod
    def get_elongated_polygons(geojson_path, alpha, min_length):
        gdf = gpd.read_file(geojson_path)

        line_polygons = []
        centers = []
        directions = []
        lengths = []

        for poly in gdf.geometry:
            if poly.geom_type != "Polygon":
                continue

            if poly.area < min_length:
                continue

            coords = np.array(poly.exterior.coords)
            center = poly.centroid
            coords_centered = coords - coords.mean(axis=0)

            pca = PCA(n_components=2)
            pca.fit(coords_centered)

            # Length and width (standard deviations * 2 for approx. extent)
            length = 2 * np.sqrt(pca.explained_variance_[0])
            width = 2 * np.sqrt(pca.explained_variance_[1])

            if length < min_length or PolygonLineCreator._ratio_not_suitable(poly, width, length, alpha):
                continue

            orientation = pca.components_[0]
            projected = coords @ orientation
            length_along_major_axis = projected.max() - projected.min()

            centers.append([center.x, center.y])
            directions.append(orientation / np.linalg.norm(orientation))
            line_polygons.append(poly)
            lengths.append(length_along_major_axis)

        return line_polygons, np.array(centers), np.array(directions), np.array(lengths)

    @staticmethod
    def group_lines_by_angle_and_perpendicular_distance(
            centers,
            directions,
            max_angle_diff=5.0,
            max_perp_dist=5.0,
            max_dist=30.0):

        n = len(centers)
        groups = []
        visited = set()

        for i in range(n):
            if i in visited:
                continue
            group = [i]
            visited.add(i)

            print(f"\nGroup {len(groups)} starting from polygon {i}")

            for j in range(n):
                if j == i:
                    continue

                center_distance = np.linalg.norm(centers[i] - centers[j])
                if center_distance > max_dist:
                    continue

                # Angle similarity check
                angle_diff = PolygonLineCreator._angle_between_vectors_deg(directions[i], directions[j])
                if angle_diff > max_angle_diff:
                    continue

                # Perpendicular distance from j to line i
                v_i = directions[i]
                p0_i = centers[i]
                pj = centers[j]
                diff_j_to_i = pj - p0_i
                proj_j_to_i = np.dot(diff_j_to_i, v_i) * v_i
                perp_vector_j_to_i = diff_j_to_i - proj_j_to_i
                perp_dist_j_to_i = np.linalg.norm(perp_vector_j_to_i)

                # Perpendicular distance from i to line j
                v_j = directions[j]
                p0_j = centers[j]
                pi = centers[i]
                diff_i_to_j = pi - p0_j
                proj_i_to_j = np.dot(diff_i_to_j, v_j) * v_j
                perp_vector_i_to_j = diff_i_to_j - proj_i_to_j
                perp_dist_i_to_j = np.linalg.norm(perp_vector_i_to_j)

                # Symmetric distance: maximum of both
                perp_dist = min(perp_dist_j_to_i, perp_dist_i_to_j)

                if perp_dist <= max_perp_dist:
                    group.append(j)
                    visited.add(j)
                    print(f"  Added {j}: angle_diff={angle_diff:.2f}°, perp_dist={perp_dist:.2f}m")

            groups.append(group)
            print(f"→ Final group size: {len(group)}")

        # Create labels
        labels = -np.ones(n, dtype=int)
        for group_id, group in enumerate(groups):
            for idx in group:
                labels[idx] = group_id

        return labels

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

        if len(idxs) < 1:
            return None, None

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
    def _angle_between_vectors_deg(v1, v2):
        """Compute the smallest angle between two normalized 2D vectors in degrees, ignoring direction."""
        dot = np.clip(np.dot(v1, v2), -1.0, 1.0)
        angle = math.acos(dot)
        angle_deg = np.degrees(angle)
        return min(angle_deg, 180 - angle_deg)

    @staticmethod
    def _ratio_not_suitable(poly, width, length, alpha):
        elongation_ratio = length / width if width > 0 else 0
        area = poly.area
        bbox_area = length * width
        min_required_ratio = alpha * (bbox_area / area)
        return elongation_ratio < min_required_ratio

    @staticmethod
    def _get_shortest_dist(j, distance_cache, length, center, direction, group):
        half_len_j = length[j] / 2
        line_j = LineString([
            center[j] - direction[j] * half_len_j,
            center[j] + direction[j] * half_len_j
        ])

        if j not in distance_cache:
            distance_cache[j] = {}

        min_dist = float("inf")

        for gid in group:
            key = tuple(sorted((j, gid)))  # Ensures (j, gid) == (gid, j)
            if key in distance_cache:
                dist = distance_cache[key]
            else:
                half_len_gid = length[gid] / 2
                line_gid = LineString([
                    center[gid] - direction[gid] * half_len_gid,
                    center[gid] + direction[gid] * half_len_gid
                ])
                dist = min(line_j.distance(line_gid), line_gid.distance(line_j))
                distance_cache[key] = dist  # Cache both directions with one key

        min_dist = min(min_dist, dist)

        return min_dist, distance_cache
