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

DEFAULT_RGB_OPTIONS = {
    'sobel': True,
    'sobel_dir': True,
    'local_std': True,
    'local_std_window': 5,
    'structure_tensor': True,
    'cc_shape': True,
    'cc_threshold': 0.2,
    'cc_min_size': 5
}
DEFAULT_PC_METRICS = ['count','mean','std','p25','p75','p95','max','density']

INPUT_LAZ_FOLDER = "/data/mcclelland/db_data/data/norm/"
INPUT_RGB_FOLDER = "/data/mcclelland/db_data/data/all_bands_r/"
OUTPUT_PC_METRICS_FOLDER = "/data/mcclelland/processed/dl_metrics/pc/"
OUTPUT_RGB_METRICS_FOLDER = "/data/mcclelland/processed/dl_metrics/rgb"

def process_pair(geotiff_path, laz_path, out_rgb, out_pc, rgb_options, pc_metrics, use_gpu_interp):
    basename = os.path.splitext(os.path.basename(laz_path))[0]
    print(f"[main] Processing {basename}")
    try:
        process_rgb_raster(geotiff_path, out_rgb, rgb_options, use_gpu_interpolation=use_gpu_interp, debug=True)
        x = True
    except Exception as e:
        print(f"[main] Error processing RGB for {basename}: {e}")
    try:
        process_point_cloud(laz_path, out_pc, metrics=pc_metrics, downscale=True, down_scale_factor=0.2, debug=True)
    except Exception as e:
        print(f"[main] Error processing PC for {basename}: {e}")
    print(f"[main] Finished {basename}")

def main(raster_folder, laz_folder, out_rgb, out_pc, n_jobs=4, use_gpu_interp=False):
    os.makedirs(out_rgb, exist_ok=True)
    os.makedirs(out_pc, exist_ok=True)
    # find files
    rasters = sorted(glob.glob(os.path.join(raster_folder, "*.tiff")))
    lazs = sorted(glob.glob(os.path.join(laz_folder, "*.laz")) + glob.glob(os.path.join(laz_folder, "*.las")))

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
    Parallel(n_jobs=n_jobs)(delayed(process_pair)(r, l, out_rgb, out_pc, DEFAULT_RGB_OPTIONS, DEFAULT_PC_METRICS, use_gpu_interp) for r, l in pairs)

    #for r, l in pairs:
    #    process_pair(r, l, out_rgb, out_pc, DEFAULT_RGB_OPTIONS, DEFAULT_PC_METRICS, use_gpu_interp)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raster_folder", required=True)
    parser.add_argument("--laz_folder", required=True)
    parser.add_argument("--out_rgb", required=True)
    parser.add_argument("--out_pc", required=True)
    parser.add_argument("--n_jobs", type=int, default=4)
    parser.add_argument("--use_gpu_interp", action="store_true")
    #args = parser.parse_args()
    #main(args.raster_folder, args.laz_folder, args.out_rgb, args.out_pc, n_jobs=args.n_jobs, use_gpu_interp=args.use_gpu_interp)
    main(INPUT_RGB_FOLDER, INPUT_LAZ_FOLDER, OUTPUT_RGB_METRICS_FOLDER, OUTPUT_PC_METRICS_FOLDER, n_jobs=8,
         use_gpu_interp=False)
