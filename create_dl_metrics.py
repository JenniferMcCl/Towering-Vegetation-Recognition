"""
main.py
Orchestrates processing over folders. Uses joblib for per-file parallelism (one job per tile).
"""

import os
import glob
import argparse
from joblib import Parallel, delayed
from dl_modules.rgb_metrics import process_rgb_raster
from dl_modules.pc_metrics import process_point_cloud
from dl_modules.hdbscan_to_raster import rasterize_vector_metrics
from ld_modules.geotiff_creator import GeoTiffCreator

DEFAULT_RGB_OPTIONS = {
    'sobel': True,
    'sobel_dir': True,
    'local_std': True,
    'local_std_window': 5,
    'structure_tensor': True,
    'cc_shape': True,
    'cc_threshold': 0.2,
    'cc_min_size': 3,
    'bbox_elongation': True,
    'local_variance': True
}

DEFAULT_PC_METRICS = ['count','mean','std','p25','p75','p95','max','density', "height_cv"]

BASE_FOLDER = "/data/mcclelland/processed/db_data/"

INPUT_LAZ_FOLDER = f"{BASE_FOLDER}data/norm/"
INPUT_RGB_FOLDER = f"{BASE_FOLDER}data/all_bands_r/"
MASK_FOLDER = f"{BASE_FOLDER}data/mask/"

BASE_METRICS_FOLDER = "/data/mcclelland/processed/dl_metrics/"
OUTPUT_PC_METRICS_FOLDER = f"{BASE_METRICS_FOLDER}pc/"
OUTPUT_RGB_METRICS_FOLDER = f"{BASE_METRICS_FOLDER}rgb/"
OUTPUT_VEC_METRICS_FOLDER = f"{BASE_METRICS_FOLDER}vector/"

path_to_polys = f"{BASE_FOLDER}data/hdbscan_polys/"
path_to_lines = f"{BASE_FOLDER}data/hdbscan_lines/"
path_to_watershed = f"{BASE_FOLDER}data/watershed/"
path_to_classified = f"{BASE_METRICS_FOLDER}classified_polys/"

path_to_annot_in = "/data/mcclelland/processed/training/vector/"
path_to_annot_out = "/data/mcclelland/processed/training/raster"


def _process_pair(geotiff_path, laz_path, out_rgb, out_pc, mask_folder, rgb_options, pc_metrics, use_gpu_interp):
    basename = os.path.splitext(os.path.basename(laz_path))[0]
    print(f"[main] Processing {basename}")
    try:
        process_rgb_raster(geotiff_path, out_rgb, mask_folder, rgb_options, use_gpu_interpolation=use_gpu_interp, debug=True)
        x = True
    except Exception as e:
        print(f"[main] Error processing RGB for {basename}: {e}")
    try:
        process_point_cloud(laz_path, out_pc, metrics=pc_metrics, downscale=True, down_scale_factor=0.2, debug=True)
        x = True
    except Exception as e:
        print(f"[main] Error processing PC for {basename}: {e}")
    print(f"[main] Finished {basename}")

def create_ras_metrics_from_base_data(n_jobs=4, use_gpu_interp=True):
    os.makedirs(OUTPUT_RGB_METRICS_FOLDER, exist_ok=True)
    os.makedirs(OUTPUT_PC_METRICS_FOLDER, exist_ok=True)

    # find files
    rasters = sorted(glob.glob(os.path.join(INPUT_RGB_FOLDER, "*.tiff")))
    lazs = sorted(glob.glob(os.path.join(INPUT_LAZ_FOLDER, "*.laz")) + glob.glob(os.path.join(INPUT_LAZ_FOLDER, "*.las")))

    # pair by basename
    laz_map = {os.path.splitext(os.path.basename(p))[0]: p for p in lazs}
    laz_map_c = {os.path.splitext(os.path.basename(p))[0].replace("_norm", ""): p for p in lazs}

    pairs = []
    for r in rasters:
        k = os.path.splitext(os.path.basename(r))[0]
        k_clean = k.replace("_all_bands_r", "")  # comparison key

        if k_clean in laz_map_c:
            original_key = os.path.splitext(os.path.basename(laz_map_c[k_clean]))[0]
            pairs.append((r, laz_map[original_key]))
        else:
            print(f"Skipping {r} — no matching LAS file found.")

    if n_jobs is None or n_jobs <= 1:
        for r, l in pairs:
            _process_pair(r, l, OUTPUT_RGB_METRICS_FOLDER, OUTPUT_PC_METRICS_FOLDER, MASK_FOLDER, DEFAULT_RGB_OPTIONS, DEFAULT_PC_METRICS, use_gpu_interp)
    else:
        print(f"[main] Found {len(pairs)} pairs, launching {n_jobs} jobs")
        Parallel(n_jobs=n_jobs)(delayed(_process_pair)(r, l, OUTPUT_RGB_METRICS_FOLDER, OUTPUT_PC_METRICS_FOLDER, MASK_FOLDER, DEFAULT_RGB_OPTIONS, DEFAULT_PC_METRICS, use_gpu_interp) for r, l in pairs)

def create_vec_metrics(n_jobs=4):

    rasterize_vector_metrics(n_jobs, path_to_polys,
                             path_to_lines,
                             path_to_watershed,
                             path_to_classified,
                             MASK_FOLDER,
                             OUTPUT_VEC_METRICS_FOLDER)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    #create_ras_metrics_from_base_data(n_jobs=16, use_gpu_interp=True)
    #create_vec_metrics(n_jobs=-1)

    GeoTiffCreator.annotated_geojsons_to_geotiffs(path_to_annot_in, MASK_FOLDER, path_to_annot_out, -32768, True)


