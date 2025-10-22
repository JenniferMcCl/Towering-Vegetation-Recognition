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

We compute **structural**, **textural**, and **LiDAR-derived height statistics** that help discriminate vegetation **by geometry & canopy behavior**, not just raw RGB.  
The output is a **raster with selectable bands** used as **DL training input** (e.g., UNet, SegFormer).

---

## RGB-DERIVED STRUCTURE METRICS

### ✅ Sobel Edge Magnitude

**Purpose:** Detect edges for field texture, row patterns, or canopy boundaries.  
**Calculation:**

```python
G = sqrt((∂I/∂x)**2 + (∂I/∂y)**2)
```

- **Crops** → parallel edges (rows)  
- **Forests** → noisy, diffuse  
- **Orchards** → isolated circular blobs  

**Sketch:**

```
Crop row → |||||||||
Forest → ~~~~~~~~
Orchard →  O   O   O
```

---

### ✅ Sobel Edge Direction

**Purpose:** Detect orientation of edges (helps separate aligned vineyards from random orchards).  
**Calculation:**

```python
theta = arctan2(∂I/∂y, ∂I/∂x)
```

- Angle in radians relative to x-axis  

---

### ✅ Local Texture Variance (Sliding Window)

**Purpose:** Capture roughness or uniformity in the canopy.  
**Calculation for window W×W:**

```python
sigma^2 = (1/N) * sum((I - mean(I))**2)
```

- **Low variance** → uniform crop fields  
- **Medium variance** → orchards  
- **High variance** → forests / hedgerows  

**Sketch:**

```
Uniform crops: -----------
Orchard:    O  O  O  O
Forest:     ~~~^^~~^^~~
```

---

### ✅ Connected Component Size & Roundness

**Purpose:** Detect individual blobs (trees) and their shape.  
**Binary thresholding:**

```python
binary_mask = gray_arr > cc_threshold
```

**Compute size and roundness:**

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

---

## LiDAR POINT CLOUD HEIGHT METRICS (per pixel or local window)

### ✅ Max / Mean / Std

```python
z_max = max(z_i)
z_mean = mean(z_i)
z_std = std(z_i)
```

- Captures canopy height and roughness  
- Useful for distinguishing **tall forest vs. crops vs. shrubs**

### ✅ Percentiles (P25, P50, P75, P95)

```python
P25, P50, P75, P95 = np.percentile(z_i, [25, 50, 75, 95])
```

- **Tall forest** → high P95  
- **Hedgerows** → mid P95, narrow footprint  
- **Crops** → low values  

### ✅ Density per pixel

```python
D = number_of_points / pixel_area
```

- **Hedgerows** → narrow dense bands  
- **Orchards** → isolated dense clusters  

### ✅ Coordinate calculation (rasterization)

```python
x_cell = x_min + c * res
y_cell = y_max - r * res
```

Where `(r, c)` are row/col indices, `res` = pixel size.

---

## Optional NaN Interpolation

- **Method:** 3×3 mean filter (PyTorch `conv2d`)  
- **Scope:** Only fills small holes inside valid regions  
- **Benefit:** Prevents filling empty zones (void land)  
- GPU-accelerated  

---

## MAIN.PY – PATHS TO CONFIGURE

```python
INPUT_LAZ_FOLDER = "/ABSOLUTE/PATH/TO/laz/"
INPUT_RGB_FOLDER = "/ABSOLUTE/PATH/TO/rgb_geotiff/"
OUTPUT_PC_METRICS_FOLDER = "/ABSOLUTE/PATH/TO/output/pc/"
OUTPUT_RGB_METRICS_FOLDER = "/ABSOLUTE/PATH/TO/output/rgb/"
```

Run:

```bash
python main.py
```

---

## NEXT STEPS

- Export metrics as NumPy arrays for DL pipeline  
- Add normalization or standardization per band  
- Generate masks for same pixel grid  
- Auto-generate `dataset.yaml` for SegFormer or UNet

