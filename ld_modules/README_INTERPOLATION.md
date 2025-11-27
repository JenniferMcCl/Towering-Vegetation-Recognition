# LiDAR to DEM / CHM Interpolation

This module generates a **Digital Elevation Model (DEM)** or **Canopy Height Model (CHM)** from LiDAR point clouds in LAS/LAZ format. The workflow consists of **gridding points, taking maximum height per pixel, and performing interpolation** to fill missing values. Optionally, points can be filtered by class (e.g., vegetation) before interpolation.

---

## 1. Max-per-Cell Gridding

LiDAR points (x_i, y_i, z_i) are first binned into a 2D raster grid:

```
x_min <= x_i <= x_max
y_min <= y_i <= y_max
```

Each pixel (row r, col c) corresponds to a bounding box:

```
x_cell = x_min + c * res
y_cell = y_max - r * res
```

Within each pixel, the **maximum height** is taken:

```
z_cell = max(z_i for all points (x_i, y_i) inside pixel (r,c))
```

Pixels with no points are initially empty (NaN).

---

## 2. Interpolation

Empty pixels are filled using **grid-based interpolation**. Supported methods include:

- **Nearest-neighbor (`nearest`)**: Assigns the value of the closest known pixel.
- **Linear (`linear`)**: Bilinear interpolation over 2x2 neighboring cells:

```
f(x, y) = f00 * (1-alpha)*(1-beta) + f10 * alpha*(1-beta) + f01 * (1-alpha)*beta + f11 * alpha*beta
```

Where:

```
alpha = (x - x0) / (x1 - x0)
beta  = (y - y0) / (y1 - y0)
```

(x0, y0) and (x1, y1) are surrounding grid cell corners, and f_ij are their max heights.

- **Other methods** (optional): Cubic or custom methods via `scipy.interpolate.RegularGridInterpolator`.

---

### 2.1 Chunked Parallel Interpolation

For large grids (e.g., 5000x5000 pixels), interpolation is performed in **row-wise chunks**:

```
Grid (5000 rows) is split into 8 chunks:
Chunk 0: rows 0–625
Chunk 1: rows 625–1250
...
Chunk 7: rows 4375–5000
```

Each chunk is processed independently using **joblib.Parallel**, then stacked to reconstruct the full raster.

---

## 3. Handling Missing Data

Pixels with no points after interpolation are filled with a user-defined `nodata_value` (default -9999):

```
DEM[r,c] =
    interpolated z if valid
    nodata_value if no points in pixel
```

This ensures the raster maintains the **full size and extent**, even with sparse points.

---

## 4. Optional Masking by Class

Points can be filtered before interpolation using a **class mask**. For example, to generate a CHM:

```
(x_i, y_i, z_i) where class_i in vegetation classes
```

This prevents interpolation from including bare ground, ensuring the CHM reflects only vegetation height.

---

## 5. Python Library Workflow

| Step | Library | Functionality |
|------|---------|---------------|
| Max-per-cell aggregation | Pandas | Group points by `(row, col)` and take `max(z)` |
| Chunked interpolation | Joblib | Parallel processing of grid rows |
| 2D Interpolation | SciPy `RegularGridInterpolator` | Computes bilinear (or linear/cubic) values at all grid points |
| Raster/plot saving | Custom `LasToFileCreator` | Converts 2D array to GeoTIFF / PNG |

---

## 6. ASCII Sketch: Workflow

```
Step 1: Sparse LAS Points
      y
      ^
      |
      |    *       *
      |  *    *       
      |        *
      +------------------> x
* = LiDAR point
```

```
Step 2: Max-per-Cell Gridding
      y
      ^
      |
      |  [0.5]  [1.2]   [ ]  
      |  [ ]    [0.8]   [ ]
      |  [1.0]  [ ]     [ ]  
      +---------------------> x
```

```
Step 3: Interpolation
      y
      ^
      |
      |  0.5   1.2   1.0
      |  0.7   0.8   0.6
      |  1.0   0.9   0.5
      +------------------> x
```

```
Step 4: Optional Masking by Class
      y
      ^
      |
      |  [ ]  [1.2]  [ ]  
      |  [ ]  [0.8]  [ ]
      |  [1.0] [ ]    [ ]  
      +------------------> x
```

```
Step 5: Final Raster Output
      y
      ^
      |
      |  0.0   1.2   0.0
      |  0.0   0.8   0.0
      |  1.0   0.0   0.5
      +------------------> x
- Nodata pixels (0.0 here for illustration) correspond to empty areas.
- DEM or CHM is now ready for saving or plotting.
```

---

## References

- SciPy `RegularGridInterpolator`: https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.RegularGridInterpolator.html  
- Pandas `drop_duplicates` for max-per-cell aggregation.  
- Joblib for parallel chunk processing to handle large rasters efficiently.

# LiDar to RGB Bands Interpolation Applied

This document explains the **mathematical and conceptual approach** for filling missing values (NaNs) in 2D arrays, such as **rasterized RGB bands from LiDAR**. The method uses a **3×3 neighborhood mean filter** and can be GPU-accelerated.

---

## 1. Conceptual Overview

Each missing pixel (NaN) is replaced by the mean of its valid neighbors in a **3×3 window**. Valid pixels remain unchanged. This is effectively a **local smoothing operation** restricted to valid data.

```
Example 3x3 patch:
[ 1.0  2.0  NaN ]
[ 4.0  NaN  6.0 ]
[ 7.0  8.0  9.0 ]
```
- NaNs are replaced using the mean of surrounding non-NaN pixels.
- Resulting patch:
```
[ 1.0  2.0  3.5 ]
[ 4.0  4.5  6.0 ]
[ 7.0  8.0  9.0 ]
```

---

## 2. Mathematical Formula

Let `A` be the input array and `B` the output array. For a NaN at position `(i,j)`:

```
B[i,j] = sum_{k=i-1}^{i+1} sum_{l=j-1}^{j+1} A[k,l] * mask[k,l] / sum_{k=i-1}^{i+1} sum_{l=j-1}^{j+1} mask[k,l]
```

Where:
```
mask[k,l] = 1 if A[k,l] is valid, 0 otherwise
```

Valid pixels are unchanged:
```
B[i,j] = A[i,j] if A[i,j] is not NaN
```

This ensures only neighboring valid pixels contribute to the mean.

---

## 3. Visualization / Sketches

**Mask and computation example:**

```
Input patch:
[ 1.0  2.0  3.0 ]
[ 4.0  NaN  6.0 ]
[ 7.0  8.0  9.0 ]

Mask of valid values:
[ 1 1 1 ]
[ 1 0 1 ]
[ 1 1 1 ]

Sum of valid neighbors: 1+2+3+4+6+7+8+9 = 40
Count of valid neighbors: 8

NaN replacement: 40 / 8 = 5.0
```

**Illustration of neighborhood averaging:**

```
[1 2 3]
[4 x 6]  -> x replaced by mean of surrounding 8 values
[7 8 9]
```

Resulting filled value: x = 5.0

---

## 4. Notes

- **3×3 window** ensures local smoothing without propagating values too far.  
- **Edges** are handled with convolution padding.  
- **GPU acceleration** (via PyTorch) enables fast processing for large rasters like RGB bands or DEMs.  
- Can be applied **before or after other processing**, e.g., before canopy height model computation.

---

## 5. References

- PyTorch 2D Convolution: https://pytorch.org/docs/stable/generated/torch.nn.functional.conv2d.html
- NaN Handling: https://pytorch.org/docs/stable/generated/torch.nan_to_num.html
- GPU acceleration concepts for raster processing.






