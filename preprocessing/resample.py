"""Explicit opt-in resampling helpers for irregular CSI recordings."""

import numpy as np


def resample_csi_amplitudes(
    amplitudes: np.ndarray,
    timestamps_us: np.ndarray,
    sample_period_us: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly resample CSI amplitudes onto a uniform time grid.

    The time axis of ``amplitudes`` is axis 1, matching the project's
    ``(channels, time[, antennas])`` recording contract. If no period is
    supplied, the median timestamp interval is used. Values outside the input
    time range are not extrapolated.
    """
    values = np.asarray(amplitudes, dtype=np.float64)
    timestamps = np.asarray(timestamps_us, dtype=np.float64)
    if values.ndim not in (2, 3):
        raise ValueError("amplitudes must have shape (channels, time[, antennas])")
    if values.shape[0] == 0 or values.shape[1] < 2:
        raise ValueError("amplitudes must contain channels and at least two samples")
    if timestamps.ndim != 1 or timestamps.size != values.shape[1]:
        raise ValueError("timestamps must be 1-D and match the time dimension")
    if not np.all(np.isfinite(timestamps)):
        raise ValueError("timestamps must be finite")
    if not np.all(np.isfinite(values)):
        raise ValueError("amplitudes must be finite")

    intervals = np.diff(timestamps)
    if np.any(intervals <= 0):
        raise ValueError("timestamps must be strictly increasing")

    if sample_period_us is None:
        sample_period_us = float(np.median(intervals))
    if not np.isfinite(sample_period_us) or sample_period_us <= 0:
        raise ValueError("sample_period_us must be finite and positive")

    duration = timestamps[-1] - timestamps[0]
    sample_count = int(np.floor(duration / sample_period_us + 1e-12)) + 1
    grid = timestamps[0] + np.arange(sample_count, dtype=np.float64) * sample_period_us

    moved = np.moveaxis(values, 1, -1)
    flattened = moved.reshape((-1, timestamps.size))
    resampled = np.stack(
        [np.interp(grid, timestamps, trace) for trace in flattened],
        axis=0,
    )
    resampled = resampled.reshape((*moved.shape[:-1], grid.size))
    return np.moveaxis(resampled, -1, 1), grid
