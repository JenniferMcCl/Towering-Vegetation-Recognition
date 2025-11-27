## Overview
This repository contains core modules in the "ld_modules" directory and an executable script used to 
preprocess, analyze, and extract features from LiDAR point clouds for environmental monitoring and STAC catalogized database creation.  
The main executable (`execute_lidar_algorithms.py`) allows standalone testing of selected algorithms, while full automation is handled in the *CreateAgriRefDatabase* repository.

---

## Main Executable: `execute_lidar_algorithms.py`

## Purpose
This script demonstrates and tests individual LiDAR processing components.  
It is **not** the automated pipeline, but a validation and inspection tool for:

- Converting LAS → normalized LAS  
- Interpolating DEM and CHM rasters  
- Detecting trees using CHM maxima or watershed  
- Creating mosaics of raster layers  
- Clustering vegetation or plant structures by class  
- Generating intermediate GeoJSON outputs  

The automated database workflow runs in:  
**CreateAgriRefDatabase / create_lidar_grid_monitoring_db.py**

---

## Functional Overview

### 1. Run vegetation clustering  
Uses `PlantClusterDetector` to cluster pre-classified points into polygons.

```
PlantClusterDetector.cluster_all_by_class(
input_laz_folder,
output_folder,
parallel=True
)
```


### 2. Normalize LiDAR + DEM interpolation  
Uses `LasToFileCreator.create_norm_las_and_interp_dem_img` to:

- Extract ground points  
- Interpolate DEM  
- Normalize height values (`z := z - DEM`)  
- Save normalized LAS and DEM visualizations  

### 3. Generate Canopy Height Model (CHM)  
Using `TreeDetector.las_to_chm_from_normalized()`:

- Rasterize normalized LAS  
- Mask vegetation classes  
- Downscale CHM resolution (optional)  
- Output: TIFF + PNG visualization + vegetation mask  

### 4. Detect Trees (max filter or watershed)

```
detector.detect_tree_top_by_max(...)
detector.detect_tree_tops_by_watershed(...)
```


Outputs tree-top points as GeoJSON circles.

### 5. Create GeoTIFF of all LiDAR attributes  
`GeoTiffCreator.las_to_geotiff()` can create a multi-band raster of:

- Height  
- Class ID  
- Vegetation indices  
- RGB values  
- With or without interpolation  

---

## Central Module: `las_to_file_creator.py`

This is one of the **core LiDAR processing modules** with functionality grouped as:

---

### A. Bounding box utilities

### `create_las_bb_geojson(path_to_las, path_to_geojson)`
- Creates a bounding-box polygon from a LAS file.
- Saves it as a GeoJSON Feature.

### `get_bbox_from_geojson(path)`
- Reads a Feature or FeatureCollection.
- Returns `(min_x, min_y, max_x, max_y)`.

---

### B. Metadata extraction

### `get_las_info(las_path)`
Extracts:
- Tile coordinates (lat/lon tile ID inferred from filename)
- EPSG code  
- Acquisition timestamp  
- Total point count  

---

### C. Rasterization and GeoTIFF creation

### `las_to_rgb_geotiff(las_path, output_tiff_path, downscale=True, down_scale_factor=1.0)`
Generates a 3-band RGB GeoTIFF (optionally downscaled).

Features:
- Auto-detects 8-bit vs. 16-bit RGB  
- Converts to uint8  
- Uses rasterization based on LiDAR x/y extent  
- Stores georeference (EPSG:25832)  

---

### D. Normalization and DEM creation

### `create_norm_las_and_interp_dem_img(old_las_path, new_las_path, dem_plot_path, dem_plot_path_p, resolution, pixel_size)`
Performs:

1. Extract ground points (classification == 2)  
2. Interpolate DEM using nearest method  
3. Replace NaNs  
4. Subtract DEM from all z-values (normalization)  
5. Save normalized LAS  
6. Save DEM raster + PNG plot  

---

### E. Interpolation and raster helpers

### `create_interp_las_save_raster_and_plot(...)`
High-performance DEM interpolation:

- Supports masking by classes  
- Parallelized interpolation using joblib  
- Handles large LiDAR tiles (5000×5000 pixels)  
- Saves raster and visualization plot  

### `save_as_raster(...)`
Writes DEM to GeoTIFF including transform + nodata.

### `save_as_plot(...)`
Creates matplotlib elevation map.

---

## Other Important Modules

### `GeoTiffCreator`
Generates multi-band GeoTIFFs from LAS including:

- Height  
- Classification  
- Vegetation Indices  
- RGB  
- Optional interpolation and downscaling  

Useful for producing DL-ready raster stacks.

---

### `TreeDetector`
Responsible for tree detection using CHM:

- CHM rasterization  
- Vegetation-mask generation  
- Tree-top detection (max filter, watershed)  
- Outputs GeoJSON circles for detected peaks  

---

### `PlantClusterDetector`
Clusters pre-classified vegetation into cohesive polygon segments:

- Uses LAS class IDs  
- Produces vector outputs (GeoJSON polygons)  
- Parallel processing support  
- Later integrated into database workflow  

---

## Integration Into CreateAgriRefDatabase
All validated algorithms incorporated here contribute to:

- Automated preprocessing  
- Database storage  
- Consistent spatial indexing  
- Pixel-level feature extraction  
- High-throughput processing across many tiles  

The modules above provide the computational primitives used in that pipeline.

