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

DEFAULT_PC_METRICS = ['count','mean','std','p25','p75','p95','max','density']

INPUT_LAZ_FOLDER = "/data/mcclelland/db_data/data/norm/"
INPUT_RGB_FOLDER = "/data/mcclelland/db_data/data/all_bands_r/"
MASK_FOLDER = "/data/mcclelland/processed/db_data/data/mask/"
OUTPUT_PC_METRICS_FOLDER = "/data/mcclelland/processed/dl_metrics/pc/"
OUTPUT_RGB_METRICS_FOLDER = "/data/mcclelland/processed/dl_metrics/rgb/"

def process_pair(geotiff_path, laz_path, out_rgb, out_pc, mask_folder, rgb_options, pc_metrics, use_gpu_interp):
    basename = os.path.splitext(os.path.basename(laz_path))[0]
    print(f"[main] Processing {basename}")
    try:
        process_rgb_raster(geotiff_path, out_rgb, mask_folder, rgb_options, use_gpu_interpolation=use_gpu_interp, debug=True)
        x = True
    except Exception as e:
        print(f"[main] Error processing RGB for {basename}: {e}")
    try:
        process_point_cloud(laz_path, out_pc, metrics=pc_metrics, downscale=True, down_scale_factor=0.2, debug=True)
    except Exception as e:
        print(f"[main] Error processing PC for {basename}: {e}")
    print(f"[main] Finished {basename}")

def create_rgb_ras_metrics(n_jobs=4, use_gpu_interp=False):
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

    print(f"[main] Found {len(pairs)} pairs, launching {n_jobs} jobs")
    Parallel(n_jobs=n_jobs)(delayed(process_pair)(r, l, OUTPUT_RGB_METRICS_FOLDER, OUTPUT_PC_METRICS_FOLDER, MASK_FOLDER, DEFAULT_RGB_OPTIONS, DEFAULT_PC_METRICS, use_gpu_interp) for r, l in pairs)

    #for r, l in pairs:
    #    process_pair(r, l, OUTPUT_RGB_METRICS_FOLDER, OUTPUT_PC_METRICS_FOLDER, MASK_FOLDER, DEFAULT_RGB_OPTIONS, DEFAULT_PC_METRICS, use_gpu_interp)

def create_vec_metrics():
    path_to_polys = "/data/mcclelland/processed/db_data/data/hdbscan_polys/"
    path_to_lines = "/data/mcclelland/processed/db_data/data/hdbscan_lines/"
    path_to_watershed = "/data/mcclelland/processed/db_data/data/hdbscan_lines/"
    path_to_masks = "/data/mcclelland/processed/db_data/data/mask/"
    output_folder = "/data/mcclelland/processed/dl_metrics/vector/"

    rasterize_vector_metrics(path_to_polys,
                                 path_to_lines,
                             path_to_watershed,
                                 path_to_masks,
                                 output_folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    #create_rgb_ras_metrics(n_jobs=8, use_gpu_interp=False)
    create_vec_metrics()
