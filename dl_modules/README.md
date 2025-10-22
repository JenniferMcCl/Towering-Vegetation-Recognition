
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
The output is a **raster with selectable bands** used as **DL training input** (e.g. UNet/SegFormer).

---

## RGB-DERIVED STRUCTURE METRICS

### ✅ Sobel Edge Magnitude (field texture & boundary sharpness)
\[
G = \sqrt{(\partial I/\partial x)^2 + (\partial I/\partial y)^2}
\]
- **Crops** → parallel edges (rows)  
- **Forests** → noisy, diffuse  
- **Orchards** → isolated circular blobs  

### ✅ Local Texture Variance (5×5 stddev)
\[
\sigma^2 = \frac{1}{N} \sum (I - \mu)^2
\]
- **Low** → fields (uniform crops)  
- **High** → forests / hedgerow chaos  

### ✅ Orientation (Sobel / Tensor)
Helps separate **vineyards** (strict aligned rows) from **random orchard trees**.

---

## LiDAR POINT CLOUD HEIGHT METRICS (per pixel or local window)

### ✅ Percentiles (P25, P50, P75, P95)
\[
P95 = \text{height where 95% of returns are below}
\]
- **Tall forest** → high P95  
- **Hedgerow** → mid P95, narrow footprint  
- **Crops** → lower values  

### ✅ Density per pixel
\[
D = \frac{\text{points}}{\text{m}^2}
\]
- **Hedgerows** → narrow dense bands  
- **Orchards** → isolated dense clusters  

---

## Optional NaN Interpolation

We use a fast **3×3 mean filter (PyTorch conv2d)**:

- **Only fills small holes** in valid areas  
- Prevents corrupting full “void land” zones  
- GPU-accelerated

---

## MAIN.PY – PATHS TO CONFIGURE

Inside `main.py`, set:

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

## NEXT STEPS (YOU CAN ASK ME)

- Export metrics as NumPy for DL pipeline
- Add data normalization
- Generate masks for the same pixel grid
- Auto-generate dataset.yaml for SegFormer or UNet
