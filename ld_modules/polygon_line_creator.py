#--------------------------------------------------------------------------------------------------------------------------------
# Name:        polygon_line_creator
# Purpose:
#
# Author:      jennifer.mcclelland
#
# Created:     2025
# Copyright:   (c) jennifer.mcclelland 2025
#
#--------------------------------------------------------------------------------------------------------------------------------

import json

import math
import numpy as np
import geopandas as gpd

from shapely.geometry import LineString, Point, MultiPoint
from shapely.ops import unary_union

from sklearn.decomposition import PCA

try:
    import alphashape
    _HAS_ALPHASHAPE = True
except Exception:
    _HAS_ALPHASHAPE = False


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
            line_merged=True,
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
                line_f, point_f = PolygonLineCreator._get_single_lines(line_id, lengths, centers, directions)
                line_features.append(line_f)
                point_features.append(point_f)
            PolygonLineCreator._create_json_from_features(line_features, point_features, output_path)

        if line_merged:
            line_features, point_features = [], []
            labels = PolygonLineCreator.group_lines_by_angle_and_perpendicular_distance(
                centers, directions, max_angle_diff, max_perp_diff, max_dist)

            unique_labels = set(labels)
            print(f"Detected {len(unique_labels) - (1 if -1 in labels else 0)} line groups")

            for line_id in unique_labels:
                if line_id == -1:
                    continue
                line_f, point_f = PolygonLineCreator._get_merged_lines(line_id, labels, lengths, centers, directions)
                if line_f is not None:
                    line_features.append(line_f)
                    point_features.append(point_f)

            PolygonLineCreator._create_json_from_features(line_features, point_features, output_path_m)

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
    def cluster_lines_to_concave_hulls(
            input_geojson_path: str,
            output_geojson_path: str,
            max_angle_diff_deg: float = 10.0,
            max_perp_dist: float = 15.0,
            max_center_dist: float = 150.0,
            alpha_scale: float = 2.5,
            use_centers_from_points: bool = False
    ):
        """
        Reads a GeoJSON containing LineString features (and optional Point features with properties.type == 'line_center'),
        clusters the *lines* by angular similarity & perpendicular/center distance, builds a concave hull per cluster,
        and writes the polygons to a new GeoJSON.

        Parameters
        ----------
        input_geojson_path : str
            Path to input GeoJSON (must contain LineString features with 'line_id' in properties;
            optionally Point features with properties {'type':'line_center','line_id':<id>} ).
        output_geojson_path : str
            Path to output GeoJSON (polygons).
        max_angle_diff_deg : float
            Maximum allowed orientation difference (degrees) for two lines to be in the same group.
        max_perp_dist : float
            Maximum symmetric perpendicular distance (map units, e.g., meters).
        max_center_dist : float
            Maximum Euclidean distance between line centers (map units).
        alpha_scale : float
            Controls concave hull tightness (smaller => tighter hull). Used to derive alpha from median line length.
        use_centers_from_points : bool
            If True and center points exist in the GeoJSON, use those; otherwise compute centers from lines.

        Returns
        -------
        geopandas.GeoDataFrame
            GeoDataFrame with one polygon per cluster and attributes: cluster_id, n_lines.
        """
        gdf = gpd.read_file(input_geojson_path)
        if gdf.empty:
            raise ValueError("Input GeoJSON has no features.")

        crs = gdf.crs

        # Separate lines and optional center points
        is_line = gdf.geometry.type.isin(["LineString", "MultiLineString"])
        gdf_lines = gdf[is_line].copy()
        if gdf_lines.empty:
            raise ValueError("No line features found in the input GeoJSON.")

        # Flatten MultiLineString to LineString by taking the longest component
        def _to_single_line(geom):
            if geom.geom_type == "LineString":
                return geom
            if geom.geom_type == "MultiLineString":
                parts = list(geom.geoms)
                parts.sort(key=lambda L: L.length, reverse=True)
                return parts[0]
            return None

        gdf_lines["geometry"] = gdf_lines["geometry"].apply(_to_single_line)
        gdf_lines = gdf_lines[gdf_lines.geometry.notnull()].reset_index(drop=True)

        # Optional: build dict of provided center points by line_id
        center_by_id = {}
        if use_centers_from_points:
            gdf_pts = gdf[~is_line & (gdf.geometry.type == "Point")]
            if not gdf_pts.empty and "line_id" in gdf_pts.columns:
                for _, r in gdf_pts.iterrows():
                    lid = r.get("line_id", None)
                    if lid is not None:
                        center_by_id[lid] = np.asarray([r.geometry.x, r.geometry.y], dtype=float)

        # Extract centers & directions for each line
        centers = []
        directions = []
        line_ids = []
        lines = []

        for _, row in gdf_lines.iterrows():
            line: LineString = row.geometry
            lid = row.get("line_id", None)
            if use_centers_from_points and (lid in center_by_id):
                center = center_by_id[lid]
                # direction from line ends
                c, d = PolygonLineCreator._line_center_and_direction(line)
                centers.append(center)
                directions.append(d)
            else:
                c, d = PolygonLineCreator._line_center_and_direction(line)
                centers.append(c)
                directions.append(d)
            line_ids.append(lid)
            lines.append(line)

        centers = np.asarray(centers, dtype=float)
        directions = np.asarray(directions, dtype=float)

        # Group lines with provided method (slightly generalized)
        labels = PolygonLineCreator.group_lines_by_angle_and_perpendicular_distance(
            centers, directions,
            max_angle_diff=max_angle_diff_deg,
            max_perp_dist=max_perp_dist,
            max_dist=max_center_dist
        )

        # Build concave hull per cluster
        polygons = []
        props = []

        unique_labels = sorted(set(labels))
        n_clusters = len([l for l in unique_labels if l != -1])
        print(f"Detected {n_clusters} line groups")

        for cluster_id in unique_labels:
            if cluster_id == -1:
                continue
            idxs = np.where(labels == cluster_id)[0]
            cluster_lines = [lines[i] for i in idxs]

            # Merge all line segments (not strictly necessary for hull, but can help)
            merged = unary_union(cluster_lines)

            # Create concave hull from endpoints of constituent lines
            hull = PolygonLineCreator._concave_hull_from_lines(cluster_lines, alpha_scale=alpha_scale)
            if hull is None or hull.is_empty:
                continue

            polygons.append(hull)
            props.append({
                "cluster_id": int(cluster_id),
                "n_lines": int(len(cluster_lines))
            })

        if not polygons:
            print("No cluster polygons created.")
            # Write empty file with same CRS
            out_gdf = gpd.GeoDataFrame(columns=["cluster_id", "n_lines", "geometry"], geometry="geometry", crs=crs)
            out_gdf.to_file(output_geojson_path, driver="GeoJSON")
            return out_gdf

        out_gdf = gpd.GeoDataFrame(props, geometry=polygons, crs=crs)
        out_gdf.to_file(output_geojson_path, driver="GeoJSON")
        print(f"Wrote {len(out_gdf)} cluster polygons to {output_geojson_path}")
        return out_gdf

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

        directions = np.array([v / np.linalg.norm(v) for v in directions])

        for i in range(n):
            if i in visited:
                continue
            group = [i]
            visited.add(i)
            #print(f"\nGroup {len(groups)} starting from polygon {i}")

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
                    #print(f"  Added {j}: angle_diff={angle_diff:.2f}°, perp_dist={perp_dist:.2f}m")

            groups.append(group)
            #print(f"→ Final group size: {len(group)}")

        labels = -np.ones(n, dtype=int)
        for group_id, group in enumerate(groups):
            for idx in group:
                labels[idx] = group_id

        return labels

    # Private Helper methods
    @staticmethod
    def _concave_hull_from_lines(lines, alpha_scale=1.5):
        """
        Build a concave hull around all line endpoints (and optionally densified points).
        Falls back to convex hull if alphashape is unavailable or geometry is too small.
        """
        # Collect endpoints of all lines

        if len(lines) > 1 and len(lines) < 4:
            return None

        pts = []
        lengths = []
        for line in lines:
            coords = list(line.coords)
            if len(coords) >= 2:
                pts.append(Point(coords[0]))
                pts.append(Point(coords[-1]))
                lengths.append(line.length)
            elif len(coords) == 1:
                pts.append(Point(coords[0]))
        if not pts:
            return None

        mp = MultiPoint(pts)
        if len(pts) < 4 or not _HAS_ALPHASHAPE:
            hull = mp.convex_hull
            return hull if hull.is_valid else None

        # Choose alpha from typical spacing/length
        median_len = np.median(lengths) if lengths else 1.0
        alpha = max(1e-6, median_len / max(1.0, alpha_scale))
        try:
            ahull = alphashape.alphashape(mp, alpha)
            geom = ahull if ahull and not ahull.is_empty else mp.convex_hull
            return geom if geom.is_valid else geom.buffer(0)
        except Exception:
            return mp.convex_hull

    @staticmethod
    def _line_center_and_direction(line: LineString):
        # center = midpoint along length; direction = end - start (normalized later)
        coords = np.asarray(line.coords)
        if len(coords) < 2:
            p = coords[0]
            return np.asarray(p, dtype=float), np.array([1.0, 0.0])
        p0 = coords[0]
        p1 = coords[-1]
        center = 0.5 * (np.asarray(p0) + np.asarray(p1))
        direction = np.asarray(p1) - np.asarray(p0)
        return center, direction

    @staticmethod
    def _get_single_lines(line_id, lengths, centers, directions):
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
    def _get_merged_lines(line_id, labels, lengths, centers, directions):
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
    def _create_json_from_features(line_features, point_features, output_path):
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
