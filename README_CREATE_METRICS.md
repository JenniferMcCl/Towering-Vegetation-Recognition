# Raster Metric Generator

This tool computes RGB-based, Point-Cloud–based, and Vector-based metrics for each tile in a structured 
remote-sensing dataset. It also rasterizes annotated vector training data. All associated modules can be found 
in the "dl_modules" directory.

## 1. Overview
The executable performs four tasks:
1. Compute RGB raster metrics.
2. Compute point cloud metrics from LAS/LAZ files.
3. Compute vector-based metrics from clustering and geometrical calculation outputs.
4. Rasterize annotated training labels into GeoTIFF format.

All tasks normalize the data after calculation.

## 2. Folder Structure Requirements

```
BASE_FOLDER/
    data/
        norm/                # Input normalized point clouds
        all_bands_r/         # Input RGB rasters
        mask/                # Mask rasters (reference georeferencing)
        hdbscan_polys/       # Poly clusters from HDBSCAN
        hdbscan_lines/       # Line clusters from HDBSCAN
        watershed/           # Watershed polygon segmentation

BASE_METRICS_FOLDER/
    pc/
    rgb/
    vector/
    classified_polys/        # Preclassified polygons for vector metrics

processed/training/
    vector/                  # Vector labels
    raster/                  # Output rasterized labels
```

## 3. Configuration Variables

These must be edited inside the script if your paths differ:

- `BASE_FOLDER`
- `BASE_METRICS_FOLDER`
- `INPUT_LAZ_FOLDER`
- `INPUT_RGB_FOLDER`
- `MASK_FOLDER`
- `INPUT_HDBSCAN_POLYS`
- `INPUT_HDBSCAN_LINES`
- `INPUT_WATERSHED_POLYS`
- `INPUT_CLASSIFIED_POLYS`
- `path_to_annot_in`
- `path_to_annot_out`

## 4. Processing Parameters

- `NO_DATA_VALUE` — value assigned to missing pixels in output rasters  
- `DOWNSCALE_FACTOR` — generalizes LAS point cloud resolution to fixed value for raster computation.  

## 5. Example Metric Definitions

### RGB metrics:
- Sobel magnitude  
- Sobel direction  
- Local standard deviation  
- Structure tensor eigenvalues  
- Connected-component shape metrics  
- BBox elongation  
- Local variance  

### PC metrics:
- Point count  
- Mean height  
- Height standard deviation  
- p25 / p75 / p95  
- Max height  
- Point density  
- Height coefficient of variation  

More details on metrics found in README_METRICS.

## 6. How the Pipeline Works

1. RGB TIFFs and LAS/LAZ point clouds are paired by matching basenames.  
2. For each pair:
   - RGB metrics are computed and saved as GeoTIFFs.
   - PC metrics are computed and saved as GeoTIFFs.
3. Vector-based metrics are computed tile-wise and rasterized.
4. Annotated training vector files are rasterized to GeoTIFF masks.

The pipeline supports CPU and GPU interpolation via `use_gpu_interp`.
RGB metrics are interpolated as standard, point cloud metrics are not.

## 7. Running the Tool

Execute:

```
python create_dl_metrics.py
```

The script will:
- Compute RGB metrics  
- Compute point cloud metrics  
- Compute vector-based metrics  
- Rasterize annotated training labels  

Parallelization is controlled with:

```
create_ras_metrics_from_base_data(n_jobs=16, use_gpu_interp=True)
create_vec_metrics(n_jobs=16)
```

Here the amount of kernels dedicated to functions can be set.

## 8. Output

You will obtain new GeoTIFFs in:

- `BASE_METRICS_FOLDER/rgb/`  
- `BASE_METRICS_FOLDER/pc/`  
- `BASE_METRICS_FOLDER/vector/`  
- `processed/training/raster/`  

## 9. Troubleshooting

- **No matching LAS file found** → Check basenames and `_norm` suffix.  
- **Empty outputs** → Check mask resolution and alignment.  
- **Slow processing** → Adapt `n_jobs`.   
