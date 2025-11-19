# Vegetation Structure & Point Cloud Metric Extraction Pipeline

This pipeline preprocesses **LiDAR (.laz) and multispectral RGB+VI GeoTIFFs** to generate **rich spatial metrics** for training a **Deep Learning segmentation model**.

## Target Vegetation Classes

1. **Cereals & Rapeseed (Tall Field Crops)**  
2. **Vineyards**  
3. **Orchards**  
4. **Forest Stands**  
5. **Hedgerows & Tree Lines**  
6. **Isolated Trees & Small Woody Groups**

---

## Purpose

We compute **structural**, **textural**, **LiDAR-derived height statistics**, and **vector-based polygon/line metrics** that help discriminate vegetation **by geometry, canopy behavior, and spatial patterns**, not just raw RGB.  
The output is a **raster with selectable bands** used as **DL training input** (e.g., UNet, SegFormer).

---

## RGB-DERIVED STRUCTURE METRICS

The RGB metrics are calculated from the multispectral GeoTIFF bands and include **edge detection, texture, connected components, and structure tensor analysis**, as well as **vegetation indices (VIs) derived from RGB bands**.

---

### Sobel Edge Magnitude

**Purpose:** Detect edges for field texture, row patterns, or canopy boundaries.  

```python
G = sqrt((∂I/∂x)**2 + (∂I/∂y)**2)
```

- Captures abrupt changes in intensity  
- **Crops** → parallel edges (rows)  
- **Forests** → noisy, diffuse  
- **Orchards** → isolated circular blobs  

**Sketch:**

```
Crop row → |||||||||
Forest → ~~~~~~~~
Orchard →  O   O   O
```

- **Units:** pixel intensity (unitless if normalized 0–1, otherwise same as input)

---

### Sobel Edge Direction

**Purpose:** Detect orientation of edges (helps separate aligned vineyards from random orchards).  

```python
theta = arctan2(∂I/∂y, ∂I/∂x)
```

- Angle in radians relative to x-axis  
- **Units:** degrees or radians, depending on implementation  

---

### Local Texture Variance / Standard Deviation

**Purpose:** Capture roughness or uniformity in the canopy.  

```python
sigma^2 = (1/N) * sum((I - mean(I))**2)
sigma = sqrt(sigma^2)
```

- **Window size:** `local_std_window` (default 5×5)  
- **Low variance** → uniform crop fields  
- **Medium variance** → orchards  
- **High variance** → forests / hedgerows  

**Sketch:**

```
Uniform crops: -----------
Orchard:    O  O  O  O
Forest:     ~~~^^~~^^~~
```

- **Units:** intensity² (variance), same as pixel units; standard deviation has same units as pixels  

---

### Structure Tensor (Eigenvalues / Orientation)

**Purpose:** Measure anisotropy and dominant edge orientation in local patches.  

```python
J = [[Ix^2, Ix*Iy],
     [Ix*Iy, Iy^2]]  # local structure tensor

eigvals, eigvecs = eigen_decomposition(J)
```

- **eigvals:** measure local anisotropy (unitless)  
- **dominant orientation:** angle of major eigenvector  
- Helps identify **row alignment** in crops or linear canopy structures  

---

### Connected Component Metrics

**Purpose:** Characterize discrete objects (blobs) in binary masks of vegetation / canopy edges.  

- **Size / Area:** number of pixels in component  
- **Roundness:**  

```python
roundness = 4 * π * area / perimeter^2
```

- **Bounding Box Elongation:** ratio of longest width / shortest width  
- Useful to quantify **tree crown shape**, **row alignment**, or **plant patch geometry**  

---

### RGB Vegetation Indices (VIs)

Derived from RGB bands to estimate vegetation greenness and density. **Unitless, typical range ≈ [-1,1] unless noted.**

| VI | Formula | Notes / Units |
|----|---------|---------------|
| **VDVI** | (2 * G − R − B) / (2 * G + R + B) | Visible-band difference vegetation index | 
| **NGRDI** | (G − R) / (G + R) | Normalized green–red difference |
| **VARI** | (G − R) / (G + R − B) | Visible atmospherically resistant index |
| **GRRI** | G / R | Green–red ratio index |
| **VEG** | G / (Ra * B * (1 − a)), a = 0.667 | Vegetative index | 
| **MGRVI** | (G² − R²) / (G² + R²) | Modified green–red vegetation index | 

- **Units:** all unitless  
- **Purpose:** highlight vegetation greenness, canopy density, or stress patterns in crops and forests  

---

### Notes

- All RGB metrics are computed per-pixel on the resampled multispectral GeoTIFF.  
- When combining with LiDAR-derived height / DSM data, some metrics (e.g., Z, VDVI) can be used to derive additional structural parameters or mask vegetation areas.  
- Window-based metrics (Local Std, Structure Tensor) use configurable window sizes; recommended default is 5×5 pixels.  

---

### Structure Tensor Metrics

**Purpose:** Analyze local orientation and anisotropy of textures.  
- Computes eigenvalues of the **structure tensor** in local windows.  
- Highlights row patterns in crops or directional hedgerows.  

---

### Connected Component Shape & Roundness

**Purpose:** Detect individual blobs (trees) and their shape.  

```python
binary_mask = gray_arr > cc_threshold
```

```python
area = number_of_pixels_in_component
perimeter = length_of_boundary
roundness = 4 * pi * area / perimeter**2
```

- **Small round blobs** → isolated trees  
- **Repeated round blobs** → orchards  
- **Elongated blobs** → hedgerows  

**Sketch:**

```
Small tree:   O
Orchard:    O  O  O
Hedgerow:  ========
```

- **Filters:** `cc_min_size` to remove tiny blobs, `bbox_elongation` for elongated structures  

---

### Local Variance

- Computes variance within sliding windows for **texture irregularity**  
- Complementary to `local_std`  

---

## LiDAR POINT CLOUD HEIGHT METRICS

- **Number of Points in 3x3 window**

```python
number_of_points
```

- **Max / Mean / Std**

```python
z_max = max(z_i)
z_mean = mean(z_i)
z_std = std(z_i)
```

- **Percentiles**  

```python
P25, P50, P75, P95 = np.percentile(z_i, [25, 50, 75, 95])
```

- **Density per pixel**  

```python
D = number_of_points / 3x3_pixel_area
```

- **Height Coefficient of Variation (CV)**
- Measures vertical heterogeneity (relative canopy roughness)
```python
cv = std_height / mean_height   → 0 = uniform flat canopy, higher = rough/irregular
```

- Coordinates mapped to raster:

```python
x_cell = x_min + c * res
y_cell = y_max - r * res
```

Where `(r, c)` are row/col indices, `res` = pixel size.

---

## VECTOR METRICS (POLYGONS, LINES, WATERSHED, CLASSIFIED)

### Polygon Metrics (HDBSCAN derived)

- **Area:**  
```python
area = polygon.area
```
- **Point Count:** number of sampled points inside polygon  

- **Bounding Box Width/Height:**  
```python
width = maxx - minx
height = maxy - miny
```
- **Mask:** binary raster (1 inside polygon, 0 outside)

---

### Line Metrics (HDBSCAN + Line Search)

- **Length:**  
```python
length = sum(segment_lengths)
```
- **Orientation:**  
```python
angle = degrees(atan2(y_end - y_start, x_end - x_start))
```
- **Mask:** binary raster (1 along line, 0 elsewhere)

---

### Watershed Polygons (Plant/Growth Points)

- **Area:**  
```python
area = polygon.area
```
- **Scaled Height:**  
```python
scaled_height = (height - min_height) / (max_height - min_height)
```
- **Mask:** binary raster (1 inside polygon, 0 outside)  
- Pixels outside any vector shape are set to **custom no-data value** (default -9999)  

---

### PC Classification (DBSCAN)

Each cluster represents a locally coherent group of LiDAR points classified by class ID and proximity.  
Metrics are computed per cluster polygon (aggregated from DBSCAN results).

- **Cluster Area (Convex Hull):**  
```python
area = cluster_hull.area
```
- **Cluster Point Count:**  
```python
n_points = len(cluster_points)
```
- **Bounding Box Width/Length:**  
```python
width = maxx - minx
length = maxy - miny
```
- **Mask:** binary raster (1 inside polygon, 0 outside)


- **Max Height (Z):**
```python
mean_z = np.max(cluster_points.z)
```
- **Min Height (Z):**
```python
mean_z = np.min(cluster_points.z)
```
- **Mean Height (Z):**  
```python
mean_z = np.mean(cluster_points.z)
```

- **Height Range:**  
```python
range_z = np.max(cluster_points.z) - np.min(cluster_points.z)
```

---

## BAND TABLE

| Source | Band | Metric / Name                         | Unit / Notes |
|--------|------|----------------------------------------|--------------|
| RGB    | 1    | Sobel Magnitude                        | unitless — gradient magnitude (pixel intensity units) |
| RGB    | 2    | Sobel Direction                        | degrees (0–360) |
| RGB    | 3    | Structure Tensor orientation (eigenval)| unitless — anisotropy / orientation measure (relative) |
| RGB    | 4    | Bounding Box Elongation                | unitless — ratio (longest_width / shortest_width) |
| RGB    | 5    | Connected Component Size               | pixels — number of pixels in component |
| RGB    | 6    | Connected Component Roundness          | unitless — 4π·area / perimeter² |
| RGB    | 7    | Local Variance                         | (pixel value)² — variance of intensity in local window |
| RGB    | 8    | Local Standard Deviation               | pixel value units — std of intensity in local window |
| RGB    | 9    | Height (Z)                             | meters (when stacked with LiDAR height) |
| RGB    | 10   | VDVI                                   | unitless — vegetation index, typical range ≈ [-1, 1] |
| RGB    | 11   | NGRDI                                  | unitless — (G−R)/(G+R), typical range ≈ [-1, 1] |
| RGB    | 12   | VARI                                   | unitless — Visible Atmospherically Resistant Index, typical range ≈ [-1, 1] |
| RGB    | 13   | GRRI                                   | unitless — green / red ratio or normalized ratio; positive, range depends on normalization |
| RGB    | 14   | VEG                                    | unitless — generic vegetation index (implementation dependent; often [−1, 1] or ≥0) |
| RGB    | 15   | MGRVI                                  | unitless — modified green–red vegetation index; typical range ≈ [-1, 1] |
| LiDAR    | 1    | Max Height                         | meters            |
| LiDAR    | 2    | Mean Height                        | meters            |
| LiDAR    | 3    | Std Height                         | meters            |
| LiDAR    | 4    | P25                                | meters            |
| LiDAR    | 5    | P50                                | meters            |
| LiDAR    | 6    | P75                                | meters            |
| LiDAR    | 7    | P95                                | meters            |
| LiDAR    | 8    | Point Density                      | points/m²         |
| LiDAR    | 9    | Height CV (Std/Mean)               | unitless          |
| Vector   | 1    | Polygon Area                       | m²                |
| Vector   | 2    | Polygon Point Count                | count             |
| Vector   | 3    | Polygon Width                      | meters            |
| Vector   | 4    | Polygon Height                     | meters            |
| Vector   | 5    | Line Length                        | meters            |
| Vector   | 6    | Line Orientation                   | degrees           |
| Vector   | 7    | Polygon Mask                       | binary            |
| Vector   | 8    | Line Mask                          | binary            |
| Vector   | 9    | Watershed Area                     | m²                |
| Vector   | 10   | Watershed Scaled Height            | scaled 0–1        |
| Vector   | 11   | Watershed Mask                     | binary            |
| Vector   | 12   | Cluster Area (Convex Hull)         | m²                |
| Vector   | 13   | Cluster Point Count                | count             |
| Vector   | 14   | Polygon Length                     | meters            |
| Vector   | 15   | Polygon Width                      | meters            |
| Vector   | 16   | Classified Mask                    | scaled 0–1        |
| Vector   | 17   | Mean Height (Z)                    | meters            |
| Vector   | 18   | Min Height (Z)                     | meters            |
| Vector   | 19   | Max Height (Z)                     | meters            |
| Vector   | 20   | Height Range (Z)                   | meters            |

---

# Rationale for RGB, LiDAR, and Object-Based Metrics in Vegetation Segmentation

Modern vegetation segmentation benefits from **multi-source fusion** — combining spectral, structural, and geometric priors extracted before model training — because deep learning models converge faster and generalize better when given **physically meaningful, semantically structured inputs** instead of only raw pixel intensities.

## RGB Texture & Structure Metrics
Metrics such as **Sobel magnitude/direction**, **local texture variance**, **structure tensor eigenvalues**, and **connected-component shape descriptors** capture **fine-grained canopy arrangement**, which is crucial for distinguishing:
- **Cereals / Crops** → regular, row-aligned anisotropic edge patterns  
- **Orchards / Vineyards** → semi-regular, circular or elongated clusters  
- **Forests & Hedgerows** → irregular, high-variance, multi-direction canopy  

Recent work (Pastore et al. 2024; Christ et al. 2023) confirms that **texture- and shape-aware metrics** are more effective than raw RGB for agricultural segmentation.

## LiDAR Height & Vertical Structure Metrics
LiDAR offers **true 3D structure**, which RGB cannot. Standard metrics such as **z_max, mean, std, P25–P95, point density**, and now **height_cv (coefficient of variation)** quantify:
- **Canopy height** (forest vs cereal vs shrub)
- **Vertical heterogeneity** (trees vs vines)
- **Structural maturity & complexity**  

Height_cv in particular is strongly correlated with **vegetation roughness and multi-story canopy structure** — recommended by Schäfer et al. (2023) and Michez et al. (2024) for forestry and biodiversity mapping as well as Bakx et al. (2019).

## Object-Based Geometry (Watershed, HDBSCAN, Lines)
Precomputing **watershed polygons** and **HDBSCAN clusters** gives deep learning explicit **plant-instance prior knowledge**:
- Each polygon approximates **individual plant / clump growth zones**  
- HDBSCAN is widely used for **unsupervised canopy segmentation** (Xu et al. 2023)  
- Derived **line orientation, elongation, and spacing** excels for separating **hedgerows, vineyards, orchards**  
- Saves GPU time by exploiting **morphological priors before DL**  

The Fu et al. (2022) paper uses an improved DBSCAN on TLS (terrestrial) point clouds for individual tree segmentation, then computes per‐object height and structural metrics.
This hybrid strategy of appears in state-of-the-art work (Weinmann et al. 2024; Zortea et al. 2024) as the **preferred approach for LiDAR+RGB fusion segmentation**.

The Cetin & Yastikli (2025) paper uses DBSCAN (plus Mean‐Shift) on airborne LiDAR to detect urban trees, showing that DBSCAN works for vegetation/woody objects in large datasets.
These demonstrate that clustering point cloud data before rasterizing object metrics is an accepted and effective approach.

Kim et al. (2024) first clusters the LiDAR point cloud into object proposals (plants) using a clustering step, then uses these clusters as input for a deep‑learning segmentation network.

Ruoppa et al. (2025) published a recent (2025) preprint about unsupervised DL segmentation of multispectral ALS point clouds.


---

## Key References

- Pastore et al. 2024 – Hyperspectral + textural crop mapping  
- Schäfer et al. 2023 – LiDAR height variability & structure metrics  
- Xu et al. 2023 – HDBSCAN for vegetation cluster delineation  
- Weinmann et al. 2024 – Spectro-structural DL fusion with pre-segmentation  
- Zortea et al. 2024 – Object-aware geometric priors in vegetation DL pipelines  

See **bib.tex** for direct links and full BibTeX entries.

## MAIN.PY – PATHS TO CONFIGURE

```python
INPUT_LAZ_FOLDER = "/ABSOLUTE/PATH/TO/laz/"
INPUT_RGB_FOLDER = "/ABSOLUTE/PATH/TO/rgb_geotiff/"
INPUT_WATERSHED_FOLDER = "/ABSOLUTE/PATH/TO/watershed_geojson/"
OUTPUT_PC_METRICS_FOLDER = "/ABSOLUTE/PATH/TO/output/pc/"
OUTPUT_RGB_METRICS_FOLDER = "/ABSOLUTE/PATH/TO/output/rgb/"
OUTPUT_VECTOR_METRICS_FOLDER = "/ABSOLUTE/PATH/TO/output/vector/"
```

Run:

```bash
python main.py
```

