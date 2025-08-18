import numpy as np
import geopandas as gpd
import math
from shapely.geometry import LineString, Point
import json
from sklearn.decomposition import PCA


class PolygonLineCreator:
    """
    A class to detect and generate oriented line features from elongated polygons.
    Lines are extracted using PCA, filtered by elongation, and grouped based on angular similarity
    and perpendicular center distances.
    """

    @staticmethod
    def detect_oriented_lines_from_polygons(
            geojson_path,
            output_path="plant_row_lines.geojson",
            output_path_m="plant_row_lines_m.geojson",
            max_angle_diff=5.0,
            max_perp_diff=5.0,
            max_dist=5.0,
            alpha=1.5,
            min_length=0.0,
            line_single=True,
            line_merged=True
    ):
        """
        Main processing function: Extracts elongated polygons, detects lines, and exports results as GeoJSON.

        Parameters:
            geojson_path (str): Path to input polygons GeoJSON.
            output_path (str): Output path for single lines.
            output_path_m (str): Output path for merged lines.
            max_angle_diff (float): Max angular difference in degrees for grouping.
            max_perp_diff (float): Max perpendicular center distance for grouping.
            max_dist (float): Max Euclidean distance between centers for grouping.
            alpha (float): Elongation factor threshold.
            min_length (float): Minimum polygon length threshold.
            line_single (bool): Whether to export individual line features.
            line_merged (bool): Whether to export merged line features.
        """
        polys, centers, directions, lengths = PolygonLineCreator.get_elongated_polygons(
            geojson_path, alpha, min_length)

        if len(centers) == 0:
            print("No elongated polygons found.")
            return

        print(f"{len(polys)} elongated polygons found.")

        if line_single:
            line_features, point_features = [], []
            for line_id in range(len(centers)):
                line_f, point_f = PolygonLineCreator.get_single_lines(line_id, lengths, centers, directions)
                line_features.append(line_f)
                point_features.append(point_f)
            PolygonLineCreator.create_json_from_features(line_features, point_features, output_path)

        if line_merged:
            line_features, point_features = [], []
            labels = PolygonLineCreator.group_lines_by_angle_and_perpendicular_distance(
                centers, directions, max_angle_diff, max_perp_diff, max_dist)

            unique_labels = set(labels)
            print(f"Detected {len(unique_labels) - (1 if -1 in labels else 0)} line groups")

            for line_id in unique_labels:
                if line_id == -1:
                    continue
                line_f, point_f = PolygonLineCreator.get_merged_lines(line_id, labels, lengths, centers, directions)
                if line_f is not None:
                    line_features.append(line_f)
                    point_features.append(point_f)

            PolygonLineCreator.create_json_from_features(line_features, point_features, output_path_m)

    @staticmethod
    def get_elongated_polygons(geojson_path, alpha, min_length):
        """
        Detect elongated polygons using PCA orientation analysis.

        Returns:
            line_polygons (list): Filtered elongated polygons.
            centers (ndarray): Polygon centroid coordinates.
            directions (ndarray): Main axis unit vectors.
            lengths (ndarray): Polygon lengths along main axis.
        """
        gdf = gpd.read_file(geojson_path)

        polys, centers, directions, lengths = [], [], [], []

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

            length = 2 * np.sqrt(pca.explained_variance_[0])
            width = 2 * np.sqrt(pca.explained_variance_[1])

            if length < min_length or PolygonLineCreator._ratio_not_suitable(poly, width, length, alpha):
                continue

            orientation = pca.components_[0]
            projected = coords @ orientation
            length_major_axis = projected.max() - projected.min()

            polys.append(poly)
            centers.append([center.x, center.y])
            directions.append(orientation / np.linalg.norm(orientation))
            lengths.append(length_major_axis)

        return polys, np.array(centers), np.array(directions), np.array(lengths)

    @staticmethod
    def group_lines_by_angle_and_perpendicular_distance(centers, directions,
                                                        max_angle_diff=5.0,
                                                        max_perp_dist=5.0,
                                                        max_dist=30.0):
        """
        Groups lines based on angular similarity and perpendicular center distance.

        Returns:
            labels (ndarray): Group labels per input line.
        """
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

                center_dist = np.linalg.norm(centers[i] - centers[j])
                if center_dist > max_dist:
                    continue

                angle_diff = PolygonLineCreator._angle_between_vectors_deg(directions[i], directions[j])
                if angle_diff > max_angle_diff:
                    continue

                # Symmetric perpendicular distance check
                perp_dist = PolygonLineCreator._symmetric_perpendicular_distance(
                    centers[i], directions[i], centers[j], directions[j])

                if perp_dist <= max_perp_dist:
                    group.append(j)
                    visited.add(j)
                    print(f"  Added {j}: angle_diff={angle_diff:.2f}°, perp_dist={perp_dist:.2f}m")

            groups.append(group)
            print(f"→ Final group size: {len(group)}")

        labels = -np.ones(n, dtype=int)
        for group_id, group in enumerate(groups):
            for idx in group:
                labels[idx] = group_id

        return labels

    @staticmethod
    def get_single_lines(line_id, lengths, centers, directions):
        """
        Generates a LineString and center point feature from a single polygon.
        """
        line_length = lengths[line_id]
        center = centers[line_id]
        direction = directions[line_id]

        p1 = center - direction * line_length / 2
        p2 = center + direction * line_length / 2

        line_geom = LineString([tuple(p1), tuple(p2)])
        point_geom = Point(tuple(center))

        return PolygonLineCreator._geojson_feature(line_geom, "mean_line", line_id), \
               PolygonLineCreator._geojson_feature(point_geom, "center_point", line_id)

    @staticmethod
    def get_merged_lines(line_id, labels, lengths, centers, directions):
        """
        Merges all lines belonging to the same group into a single longer LineString.
        """
        idxs = np.where(labels == line_id)[0]
        if len(idxs) < 1:
            return None, None

        cluster_centers = centers[idxs]
        cluster_dirs = directions[idxs]
        cluster_lengths = lengths[idxs]

        mean_dir = cluster_dirs.mean(axis=0)
        mean_dir /= np.linalg.norm(mean_dir)

        projections = []
        for center, length in zip(cluster_centers, cluster_lengths):
            half_len = length / 2
            start = center - mean_dir * half_len
            end = center + mean_dir * half_len
            projections.extend([
                (start, np.dot(start, mean_dir)),
                (end, np.dot(end, mean_dir))
            ])

        projections.sort(key=lambda tup: tup[1])
        p1 = projections[0][0]
        p2 = projections[-1][0]

        line_geom = LineString([tuple(p1), tuple(p2)])
        point_geom = Point(tuple((p1 + p2) / 2))

        line_feature = PolygonLineCreator._geojson_feature(line_geom, "merged_line", line_id, members=idxs.tolist())
        point_feature = PolygonLineCreator._geojson_feature(point_geom, "line_center", line_id)

        return line_feature, point_feature

    @staticmethod
    def create_json_from_features(line_features, point_features, output_path):
        """
        Saves GeoJSON FeatureCollection to disk.
        """
        feature_collection = {
            "type": "FeatureCollection",
            "features": line_features + point_features,
            "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::25832"}}
        }
        with open(output_path, "w") as f:
            json.dump(feature_collection, f)
        print(f"Saved {len(line_features)} lines and {len(point_features)} points to {output_path}")

    # Utility Methods
    @staticmethod
    def _angle_between_vectors_deg(v1, v2):
        dot = np.clip(np.dot(v1, v2), -1.0, 1.0)
        angle_rad = math.acos(dot)
        return min(np.degrees(angle_rad), 180 - np.degrees(angle_rad))

    @staticmethod
    def _ratio_not_suitable(poly, width, length, alpha):
        elongation_ratio = length / width if width > 0 else 0
        area = poly.area
        bbox_area = length * width
        min_required_ratio = alpha * (bbox_area / area)
        return elongation_ratio < min_required_ratio

    @staticmethod
    def _geojson_feature(geometry, geom_type, line_id, members=None):
        feature = {
            "type": "Feature",
            "geometry": json.loads(gpd.GeoSeries([geometry]).to_json())["features"][0]["geometry"],
            "properties": {"line_id": int(line_id), "type": geom_type}
        }
        if members is not None:
            feature["properties"]["members"] = members
        return feature

    @staticmethod
    def _symmetric_perpendicular_distance(p1, v1, p2, v2):
        """
        Computes the minimal perpendicular distance between two center points projected onto each other's axes.
        """
        d1 = p2 - p1
        proj1 = np.dot(d1, v1) * v1
        perp1 = d1 - proj1
        dist1 = np.linalg.norm(perp1)

        d2 = p1 - p2
        proj2 = np.dot(d2, v2) * v2
        perp2 = d2 - proj2
        dist2 = np.linalg.norm(perp2)

        return min(dist1, dist2)
