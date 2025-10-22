"""
utils.py
Helper utilities including PyTorch-based NaN interpolation and masked interpolation region helpers.
"""

import numpy as np

def interpolate_nans_ground_values(arr):
    """
    Fills NaNs in a 2D array using 3x3 mean filter (PyTorch GPU accelerated).
    Falls back to a CPU implementation if torch not available.
    """
    try:
        import torch
        import torch.nn.functional as F
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        t = torch.tensor(arr, dtype=torch.float32, device=device)
        mask = ~torch.isnan(t)

        t_filled = torch.nan_to_num(t, nan=0.0)
        mask_f = mask.float()

        kernel = torch.ones((1, 1, 3, 3), device=device)
        t_sum = F.conv2d(t_filled.unsqueeze(0).unsqueeze(0), kernel, padding=1)
        m_sum = F.conv2d(mask_f.unsqueeze(0).unsqueeze(0), kernel, padding=1)

        filled = torch.where(mask, t, t_sum / torch.clamp(m_sum, min=1))
        return filled.squeeze().cpu().numpy()
    except Exception:
        # Fallback CPU implementation using convolution with numpy
        from scipy.ndimage import convolve
        nan_mask = ~np.isnan(arr)
        arr_zero = np.nan_to_num(arr, nan=0.0)
        kernel = np.ones((3,3), dtype=float)
        sum_vals = convolve(arr_zero, kernel, mode='mirror')
        count_vals = convolve(nan_mask.astype(float), kernel, mode='mirror')
        with np.errstate(invalid='ignore', divide='ignore'):
            filled = np.where(nan_mask, arr, sum_vals / np.clip(count_vals, 1, None))
        return filled
