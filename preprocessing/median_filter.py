"""Temporal median filtering for CSI amplitude arrays."""

import numpy as np
from scipy.ndimage import median_filter


def apply_median_filter(
    amplitudes: np.ndarray, window_size: int, time_axis: int = 1
) -> np.ndarray:
    """Apply a centered median filter along the specified time axis."""
    if amplitudes.ndim not in (2, 3):
        raise ValueError(
            f"Expected amplitudes shaped (channels, time[, antennas]), got {amplitudes.shape}"
        )
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer")

    resolved_axis = time_axis if time_axis >= 0 else amplitudes.ndim + time_axis
    if resolved_axis < 0 or resolved_axis >= amplitudes.ndim:
        raise ValueError(
            f"time_axis {time_axis} out of range for array with {amplitudes.ndim} dims"
        )

    filter_size = [1] * amplitudes.ndim
    filter_size[resolved_axis] = window_size
    return median_filter(amplitudes, size=filter_size, mode="nearest")