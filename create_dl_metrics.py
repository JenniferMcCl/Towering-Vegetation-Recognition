#--------------------------------------------------------------------------------------------------------------------------------
# Name:        create_dl_metrics
# Purpose:     Orchestrates processing over folders. Uses joblib for per-file parallelism (one job per tile).
#
# Author:      jennifer.mcclelland
#
# Created:     2025
# Copyright:   (c) jennifer.mcclelland 2025
#
#--------------------------------------------------------------------------------------------------------------------------------

import os
import glob

# Used to parallize workload
from joblib import Parallel, delayed

# Internal imports
from dl_modules.rgb_metrics import compute_rgb_raster_metrics
from dl_modules.pc_metrics import compute_pc_metrics
from dl_modules.vector_results_to_raster import compute_vector_based_metrics
from ld_modules.geotiff_creator import GeoTiffCreator

# This is working on the test data structure in the processed folder
BASE_FOLDER = "/data/mcclelland/processed/db_data/"
BASE_METRICS_FOLDER = "/data/mcclelland/processed/dl_metrics/"

# This is the input for the RGB and PC Metrics
INPUT_LAZ_FOLDER = f"{BASE_FOLDER}data/norm/"
INPUT_RGB_FOLDER = f"{BASE_FOLDER}data/all_bands_r/"
MASK_FOLDER = f"{BASE_FOLDER}data/mask/"

# This is for the input for the Vector based metrics
INPUT_HDBSCAN_POLYS = f"{BASE_FOLDER}data/hdbscan_polys/"
INPUT_HDBSCAN_LINES = f"{BASE_FOLDER}data/hdbscan_lines/"
INPUT_WATERSHED_POLYS = f"{BASE_FOLDER}data/watershed/"
INPUT_CLASSIFIED_POLYS = f"{BASE_METRICS_FOLDER}classified_polys/"

# This is for the output of the calculated metrics
OUTPUT_PC_METRICS_FOLDER = f"{BASE_METRICS_FOLDER}pc/"
OUTPUT_RGB_METRICS_FOLDER = f"{BASE_METRICS_FOLDER}rgb/"
OUTPUT_VEC_METRICS_FOLDER = f"{BASE_METRICS_FOLDER}vector/"

# This is to rasterize the training data
path_to_annot_in = "/data/mcclelland/processed/training/vector/"
path_to_annot_out = "/data/mcclelland/processed/training/raster/"

NO_DATA_VALUE = -32768
DOWNSCALE_FACTOR = 0.2

# These are the RGB metrics that can be calculated.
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

# These are the PC metrics that can be calculated.
DEFAULT_PC_METRICS = ['count','mean','std','p25','p75','p95','max','density', "height_cv"]

# Helper method used to run processes in parallel
def _process_pair(rgb_geotiff_folder, laz_folder, out_rgb, out_pc, mask_folder, rgb_options, pc_metrics, use_gpu_interp):
    """
            Rasterizes polygons from GeoJSON files to GeoTIFFs using the resolution and georeferencing
            of corresponding mask files. Each pixel value encodes <macroclass_id>.<class_id>.

            Parameters
            ----------
            rgb_geotiff_folder : str
                Folder containing input rasterized geotiffs.
            laz_folder : str
                Folder containing input pc laz files.
            out_rgb : str
                Output folder where the rgb metrics will be written.
            out_pc : str
                Output folder where the pc metrics will be written.
            use_gpu_interp : bool
                Flag to set when interp should be used.
    """

    basename = os.path.splitext(os.path.basename(laz_folder))[0]
    print(f"[main] Processing {basename}")
    try:
        compute_rgb_raster_metrics(rgb_geotiff_folder, out_rgb, mask_folder, rgb_options, use_gpu_interpolation=use_gpu_interp, debug=True)
    except Exception as e:
        print(f"[main] Error processing RGB for {basename}: {e}")
    try:
        compute_pc_metrics(laz_folder, out_pc, metrics=pc_metrics, downscale=True, down_scale_factor=DOWNSCALE_FACTOR, debug=True)
    except Exception as e:
        print(f"[main] Error processing PC for {basename}: {e}")
    print(f"[main] Finished {basename}")

def create_ras_metrics_from_base_data(n_jobs=4, use_gpu_interp=True):
    """
        This is to execute calculation of the rgb and pc metrics in the dedicated folders.
        For each type and each tile a geotiff is created.

        Parameters
        ----------
        n_jobs: Amount of kernels to use for precessing
        use_gpu_interp: Flag to set when interp should be used.
    """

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
    """
        This is to execute calculation of the vector based metrics in the dedicated folder.
        For each type and each tile a geotiff is created.

        Parameters
        ----------
        n_jobs: Amount of kernels to use for precessing
    """

    compute_vector_based_metrics(n_jobs, INPUT_HDBSCAN_POLYS,
                                 INPUT_HDBSCAN_LINES,
                                 INPUT_WATERSHED_POLYS,
                                 INPUT_CLASSIFIED_POLYS,
                                 MASK_FOLDER,
                                 OUTPUT_VEC_METRICS_FOLDER)

if __name__ == "__main__":
    create_ras_metrics_from_base_data(n_jobs=16, use_gpu_interp=True)
    create_vec_metrics(n_jobs=16)

    # This is to rasterize the annotated vector files
    GeoTiffCreator.annotated_geojsons_to_geotiffs(path_to_annot_in, MASK_FOLDER, path_to_annot_out, NO_DATA_VALUE, True)


