import laspy
import os
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from skimage import io
from skimage.exposure import match_histograms
import rasterio
from rasterio.transform import from_origin
from scipy.ndimage import gaussian_filter
from scipy.interpolate import griddata


class LasToFileCreator:

    @staticmethod
    def ensure_rgb(image):
        """Ensure the image has exactly 3 channels (RGB)."""
        if image.ndim == 2:  # Grayscale to RGB
            return np.stack([image] * 3, axis=-1)
        elif image.shape[2] == 4:  # RGBA to RGB
            return image[:, :, :3]
        elif image.shape[2] == 3:
            return image
        else:
            raise ValueError(f"Unexpected image shape: {image.shape}")

    @staticmethod
    def prepare_image_for_deepforest(input_image_path, reference_image_path, output_image_path, gamma=0.45455,
                                     apply_histogram_matching=False, black_clip_threshold=5):
        """
        Adjusts input image for DeepForest processing by:
        - Applying gamma correction.
        - Matching histogram to reference image.
        - Replacing near-black areas.
        - Saving result as PNG.

        Parameters:
        - input_image_path: Path to your (problematic) image.
        - reference_image_path: Path to reference image that works well.
        - output_image_path: Path to save adjusted PNG.
        - gamma: Gamma correction factor (default: 0.45455).
        - apply_histogram_matching: Apply histogram alignment (default: True).
        - black_clip_threshold: Replace pixels where all channels <= this threshold.
        """

        def apply_gamma_correction(image, gamma_value):
            inv_gamma = 1.0 / gamma_value
            image_float = image / 255.0
            corrected = np.power(image_float, inv_gamma)
            return np.clip(corrected * 255, 0, 255).astype(np.uint8)

        def replace_near_black_pixels(image, threshold=5, replacement_value=100):
            mask = np.all(image <= threshold, axis=2)
            print("Amount under threshold:", mask.sum())
            image[mask] = replacement_value
            return image

        # Load images
        input_img = io.imread(input_image_path)
        ref_img = io.imread(reference_image_path)

        # Ensure uint8
        input_img = input_img.astype(np.uint8)
        ref_img = ref_img.astype(np.uint8)

        # Step 1: Gamma correction
        #input_img = apply_gamma_correction(input_img, gamma)

        # Step 2: Histogram matching (optional)
        if apply_histogram_matching:
            input_img = LasToFileCreator.ensure_rgb(input_img)
            ref_img = LasToFileCreator.ensure_rgb(ref_img)
            input_img = match_histograms(input_img, ref_img, channel_axis=-1).astype(np.uint8)

        # Step 3: Clip / replace near-black pixels
        input_img = replace_near_black_pixels(input_img, threshold=black_clip_threshold)

        # Step 4: Save adjusted image
        plt.imsave(output_image_path, input_img)
        print(f"✅ Adjusted image saved to {output_image_path}")

        return output_image_path

    @staticmethod
    def las_to_topview_png(las_path: str, output_png_path: str,
                           downscale: bool = False, down_scale_factor: float = 2.0):
        """
        Creates a top-down RGB image from LAS file.

        Parameters:
            las_path (str): Path to LAS file.
            output_png_path (str): Output PNG path.
            downscale (bool): Whether to downscale image.
            down_scale_factor (float): Scaling factor if downscale is True.
        """

        # Load LAS file
        las = laspy.read(las_path)
        x, y = las.x, las.y

        # RGB values (normalize to 0-255)
        if hasattr(las, 'red') and hasattr(las, 'green') and hasattr(las, 'blue'):
            r = las.red.astype(np.float32)
            g = las.green.astype(np.float32)
            b = las.blue.astype(np.float32)
            max_rgb = np.max([r.max(), g.max(), b.max()])
            divisor = 65535.0 if max_rgb > 255 else 255.0
            r = (r / divisor * 255).astype(np.uint8)
            g = (g / divisor * 255).astype(np.uint8)
            b = (b / divisor * 255).astype(np.uint8)
        else:
            print("LAS file has no RGB data. Assigning gray.")
            r = g = b = np.full_like(x, fill_value=128, dtype=np.uint8)

        # Shift and scale coordinates to image space
        x_min, y_min = x.min(), y.min()
        x_shifted = x - x_min
        y_shifted = y - y_min

        resolution = 0.1  # meters per pixel

        width = int(np.ceil(x_shifted.max() / resolution))
        height = int(np.ceil(y_shifted.max() / resolution))

        x_shifted = (x_shifted / resolution).astype(int)
        y_shifted = (y_shifted / resolution).astype(int)

        if downscale:
            width = int(width / down_scale_factor)
            height = int(height / down_scale_factor)
            x_shifted = (x_shifted / down_scale_factor).astype(np.int32)
            y_shifted = (y_shifted / down_scale_factor).astype(np.int32)
        else:
            x_shifted = x_shifted.astype(np.int32)
            y_shifted = y_shifted.astype(np.int32)

            # Create canvas
        image = np.zeros((height + 1, width + 1, 3), dtype=np.uint8)

        # Map RGB into image using top view
        image[y_shifted, x_shifted, 0] = r
        image[y_shifted, x_shifted, 1] = g
        image[y_shifted, x_shifted, 2] = b

        # Save image
        os.makedirs(os.path.dirname(output_png_path), exist_ok=True)
        plt.imsave(output_png_path, image)
        print(f"Saved topview RGB image to {output_png_path}")
        print("The width is ", width, "and the height is ", height)

    @staticmethod
    def las_to_geotiff(las_path: str, output_tiff_path: str,
                       downscale: bool = False, down_scale_factor: float = 2.0,
                       gamma: float = 1.0,
                       smooth_shadows: bool = False,
                       smoothing_sigma: float = 1.0):
        """
        Converts a LAS file to a GeoTIFF with optional gamma correction and color smoothing.
        RGB bands and Height band.

        Parameters:
            las_path (str): Path to LAS file.
            output_tiff_path (str): Output GeoTIFF path.
            downscale (bool): Whether to downscale.
            down_scale_factor (float): Factor for downscaling.
            gamma (float): Gamma correction value (<1.0 brightens shadows).
            smooth_shadows (bool): Apply Gaussian smoothing to RGB.
            smoothing_sigma (float): Sigma for smoothing.
        """
        las = laspy.read(las_path)
        x, y, z = las.x, las.y, las.z

        if hasattr(las, 'red') and hasattr(las, 'green') and hasattr(las, 'blue'):
            r = las.red
            g = las.green
            b = las.blue
            max_rgb = 65535 if r.max() > 255 else 255
            r = (r / max_rgb * 255).astype(np.uint8)
            g = (g / max_rgb * 255).astype(np.uint8)
            b = (b / max_rgb * 255).astype(np.uint8)
        else:
            print("⚠️ No RGB data found. Using white.")
            r = np.full_like(x, 255, dtype=np.uint8)
            g = np.full_like(y, 255, dtype=np.uint8)
            b = np.full_like(z, 255, dtype=np.uint8)

        # Gamma correction
        if gamma != 1.0:
            r = np.clip(255 * (r / 255.0) ** gamma, 0, 255).astype(np.uint8)
            g = np.clip(255 * (g / 255.0) ** gamma, 0, 255).astype(np.uint8)
            b = np.clip(255 * (b / 255.0) ** gamma, 0, 255).astype(np.uint8)

        # Shift coordinates
        x_min, y_min = x.min(), y.min()
        x_shifted = x - x_min
        y_shifted = y - y_min

        pixel_size = 1.0 * down_scale_factor if downscale else 1.0

        width = int(np.ceil(x_shifted.max() / pixel_size)) + 1
        height = int(np.ceil(y_shifted.max() / pixel_size)) + 1

        print(f"Output image: {width} x {height} pixels")

        img_r = np.zeros((height, width), dtype=np.float32)
        img_g = np.zeros((height, width), dtype=np.float32)
        img_b = np.zeros((height, width), dtype=np.float32)

        col = (x_shifted / pixel_size).astype(int)
        row = height - (y_shifted / pixel_size).astype(int) - 1

        img_r[row, col] = r
        img_g[row, col] = g
        img_b[row, col] = b

        assert img_r.shape == (height, width)
        assert img_g.shape == (height, width)
        assert img_b.shape == (height, width)

        if smooth_shadows:
            img_r = gaussian_filter(img_r, sigma=smoothing_sigma)
            img_g = gaussian_filter(img_g, sigma=smoothing_sigma)
            img_b = gaussian_filter(img_b, sigma=smoothing_sigma)

        img_r = np.clip(img_r, 0, 255).astype(np.uint8)
        img_g = np.clip(img_g, 0, 255).astype(np.uint8)
        img_b = np.clip(img_b, 0, 255).astype(np.uint8)
        img_combined = np.stack([img_r, img_g, img_b], axis=0)  # Shape: (3, height, width)

        transform = from_origin(x_min, y_min + pixel_size * height, pixel_size, pixel_size)

        os.makedirs(os.path.dirname(output_tiff_path), exist_ok=True)

        with rasterio.open(
                output_tiff_path,
                'w',
                driver='GTiff',
                height=height,
                width=width,
                count=3,
                dtype=rasterio.uint8,
                transform=transform,
                crs='EPSG:25832'
        ) as dst:
            dst.write(img_combined)
            dst.update_tags(1, description='Red (gamma corrected)')
            dst.update_tags(2, description='Green (gamma corrected)')
            dst.update_tags(3, description='Blue (gamma corrected)')

        print(f"✅ Saved GeoTIFF to {output_tiff_path}")

    @staticmethod
    def compare_images(image_path1, image_path2, show_histogram=True):
        """
        Compares two images by checking size, channels, pixel range, average brightness, and histogram.

        Args:
            image_path1 (str): Path to the first image (e.g. DeepForest sample).
            image_path2 (str): Path to your image.
            show_histogram (bool): Whether to display brightness histograms.
        """

        def load_and_check(path):
            if not os.path.exists(path):
                raise FileNotFoundError(f"Image not found: {path}")
            img = Image.open(path).convert("RGB")  # Ensure 3 channels

            arr = np.array(img)
            brightness = arr.mean(axis=2)  # Per-pixel average brightness

            print(f"\n--- Image: {os.path.basename(path)} ---")
            print(f"Size (W x H): {img.size}")
            print(f"Array shape (H x W x C): {arr.shape}")
            print(f"Pixel value range: {arr.min()} to {arr.max()}")
            print(f"Average brightness: {brightness.mean():.2f}")
            print(f"Brightness stddev (contrast estimate): {brightness.std():.2f}")
            print(f"Aspect ratio: {img.size[0] / img.size[1]:.3f}")
            print(img.info)

            return arr, brightness

        # Load and analyze both images
        arr1, brightness1 = load_and_check(image_path1)
        print("This is the brightness array: ", brightness1.flatten())
        arr2, brightness2 = load_and_check(image_path2)
        print("This is the brightness array: ", brightness2.flatten())

        # Plot histograms
        if show_histogram:
            plt.figure(figsize=(10, 4))
            plt.hist(brightness1.flatten(), bins=50, alpha=0.5, label='Sample Image')
            plt.hist(brightness2.flatten(), bins=50, alpha=0.5, label='Your Image')
            plt.xlabel("Brightness (0-255)")
            plt.ylabel("Pixel Count")
            plt.legend()
            plt.title("Brightness Histogram Comparison")
            plt.show()

        print("\n✅ Comparison complete. Please paste the output here.")

    @staticmethod
    def las_to_geotiff_p2r_rgb(las_path, output_tiff_path, resolution=0.2, include_height=True, include_vi=True):
        las = laspy.read(las_path)
        x, y, z = las.x, las.y, las.z

        # RGB in 0-65535 or 0-255 depending on LAS version
        red = las.red.astype(np.float32)
        green = las.green.astype(np.float32)
        blue = las.blue.astype(np.float32)

        # Normalize to 0-255
        if red.max() > 255:
            red = (red / 65535.0) * 255
            green = (green / 65535.0) * 255
            blue = (blue / 65535.0) * 255

        x_min, y_min = x.min(), y.min()
        x_max, y_max = x.max(), y.max()

        width = int(np.ceil((x_max - x_min) / resolution))
        height = int(np.ceil((y_max - y_min) / resolution))

        transform = from_origin(x_min, y_max, resolution, resolution)

        # Initialize rasters (with NaNs or 0)
        raster_r = np.full((height, width), np.nan, dtype=np.float32)
        raster_g = np.full((height, width), np.nan, dtype=np.float32)
        raster_b = np.full((height, width), np.nan, dtype=np.float32)
        raster_z = np.full((height, width), np.nan, dtype=np.float32) if include_height else None

        col_indices = np.floor((x - x_min) / resolution).astype(int)
        row_indices = np.floor((y_max - y) / resolution).astype(int)

        # Fill rasters: for simplicity, store RGB of max Z point per pixel
        for col, row, r, g, b, z_val in zip(col_indices, row_indices, red, green, blue, z):
            if 0 <= row < height and 0 <= col < width:
                if np.isnan(raster_z[row, col]) or z_val > raster_z[row, col]:
                    raster_r[row, col] = r
                    raster_g[row, col] = g
                    raster_b[row, col] = b
                    if include_height:
                        raster_z[row, col] = z_val

        # Replace NaNs
        #raster_r = np.nan_to_num(raster_r, nan=0.0).astype(np.uint8)
        #raster_g = np.nan_to_num(raster_g, nan=0.0).astype(np.uint8)
        #raster_b = np.nan_to_num(raster_b, nan=0.0).astype(np.uint8)

        raster_r = LasToFileCreator.interpolate_nans(raster_r)
        raster_g = LasToFileCreator.interpolate_nans(raster_g)
        raster_b = LasToFileCreator.interpolate_nans(raster_b)

        if include_height:
            #raster_z = np.nan_to_num(raster_z, nan=0.0).astype(np.float32)
            raster_z = LasToFileCreator.interpolate_nans(raster_z)

        veg_indexies = {}
        if include_vi:
            veg_indexies = LasToFileCreator.calculate_vegetation_indices(raster_r, raster_g, raster_b)

        # Write GeoTIFF
        bands_count = 4 + len (veg_indexies) if include_height else 3 + len (veg_indexies)

        os.makedirs(os.path.dirname(output_tiff_path), exist_ok=True)
        with rasterio.open(
                output_tiff_path,
                'w',
                driver='GTiff',
                height=height,
                width=width,
                count=bands_count,
                dtype=rasterio.uint8 if not include_height else rasterio.float32,
                crs='EPSG:25832',
                transform=transform
        ) as dst:
            dst.write(raster_r, 1)
            dst.update_tags(1, description='Red')
            dst.write(raster_g, 2)
            dst.update_tags(2, description='Green')
            dst.write(raster_b, 3)
            dst.update_tags(3, description='Blue')

            if include_height:
                # Rasterio requires same dtype across bands unless explicitly handled, so write height separately if needed
                dst.write(raster_z.astype(rasterio.float32), 4)
                dst.update_tags(4, description='Height (max Z)')

            if include_vi:
                # Start after height band if included, else after RGB
                start_band = 4 if not include_height else 5

                for idx_name, idx_array in veg_indexies.items():
                    dst.write(idx_array.astype(rasterio.float32), start_band)
                    dst.update_tags(start_band, description=f'{idx_name} vegetation index')
                    start_band += 1

        print(f"✅ Saved {bands_count}-band GeoTIFF to {output_tiff_path}")


    @staticmethod
    def calculate_vegetation_indices(r, g, b, r_lambda1=None, r_lambda2=None, r_lambda3=None):
        """
        Calculate various vegetation indices from R, G, B arrays.

        Parameters:
        r, g, b: numpy arrays (same shape) representing Red, Green, and Blue reflectances.
        r_lambda1, r_lambda2, r_lambda3: numpy arrays or None (same shape). Needed for MS-VIs.

        Returns:
        Dictionary of vegetation indices, each as a numpy array.
        """
        epsilon = 1e-10  # to avoid division by zero

        # RGB-VIs
        vdvi = (2 * g - r - b) / (2 * g + r + b + epsilon)
        ngrdi = (g - r) / (g + r + epsilon)
        vari = (g - r) / (g + r - b + epsilon)
        grri = g / (r + epsilon)
        a = 0.667
        veg = g / (np.power(r, a) * np.power(b, (1 - a)) + epsilon)
        mgrvi = (g ** 2 - r ** 2) / (g ** 2 + r ** 2 + epsilon)

        # MS-VIs (only calculated if appropriate bands provided)
        indices = {
            'VDVI': vdvi,
            'NGRDI': ngrdi,
            'VARI': vari,
            'GRRI': grri,
            'VEG': veg,
            'MGRVI': mgrvi
        }

        if r_lambda1 is not None and r_lambda2 is not None:
            ndsi = (r_lambda1 - r_lambda2) / (r_lambda1 + r_lambda2 + epsilon)
            sr = r_lambda1 / (r_lambda2 + epsilon)
            indices['NDSI'] = ndsi
            indices['SR'] = sr

            if r_lambda3 is not None:
                mndsi = (r_lambda1 - r_lambda2) / (r_lambda1 - r_lambda3 + epsilon)
                indices['MNDSI'] = mndsi

        return indices

    @staticmethod
    def interpolate_nans(arr):
        """
        Interpolates NaN values in a 2D numpy array using griddata.

        Parameters:
        arr : 2D numpy array (with NaNs)

        Returns:
        arr_filled : 2D numpy array (with NaNs interpolated)
        """
        x, y = np.meshgrid(np.arange(arr.shape[1]), np.arange(arr.shape[0]))
        mask = ~np.isnan(arr)

        # Interpolate over NaN positions
        arr_filled = griddata(
            (x[mask], y[mask]),  # known points
            arr[mask],  # known values
            (x[~mask], y[~mask]),  # points to interpolate
            method='linear'
        )

        # Replace NaNs in original array
        arr_out = arr.copy()
        arr_out[~mask] = arr_filled

        return arr_out



