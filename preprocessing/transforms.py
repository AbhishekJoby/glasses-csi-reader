"""Signal transformations used by the preprocessing pipeline."""

import numpy as np

from preprocessing.median_filter import apply_median_filter


def select_subcarrier_trace(amplitudes: np.ndarray, subcarrier: int) -> np.ndarray:
    """Return one channel's time series, using the first antenna when present."""
    if subcarrier < 0 or subcarrier >= amplitudes.shape[0]:
        raise ValueError(
            f"Subcarrier {subcarrier} is out of range for {amplitudes.shape[0]} channels"
        )
    if amplitudes.ndim == 3:
        return amplitudes[subcarrier, :, 0]
    if amplitudes.ndim == 2:
        return amplitudes[subcarrier]
    raise ValueError(
        f"Expected amplitudes shaped (channels, time[, antennas]), got {amplitudes.shape}"
    )


def amplitude_to_decibels(amplitudes: np.ndarray) -> np.ndarray:
    """Convert linear amplitude to dB relative to unit amplitude."""
    amplitudes = np.asarray(amplitudes, dtype=np.float64)
    return 20 * np.log10(np.maximum(amplitudes, 1e-12))


def to_cst_tensor(amplitudes: np.ndarray) -> np.ndarray:
    """Convert (subcarriers, time[, antennas]) to (antennas, subcarriers, time)."""
    if amplitudes.ndim == 2:
        return np.expand_dims(amplitudes, axis=0)
    if amplitudes.ndim == 3:
        return np.transpose(amplitudes, (2, 0, 1))
    raise ValueError(
        f"Expected amplitudes shaped (subcarriers, time[, antennas]), got {amplitudes.shape}"
    )


def normalize_csi_window(
    window: np.ndarray,
    method: str = "zscore",
    ref_mean: float | None = None,
    ref_std: float | None = None,
) -> np.ndarray:
    """Normalize a CSI tensor with z-score or legacy scaling."""
    window = np.asarray(window, dtype=np.float32)
    if method == "zscore":
        mean = float(window.mean()) if ref_mean is None else float(ref_mean)
        std = float(window.std()) if ref_std is None else float(ref_std)
        return (window - mean) / (std + 1e-6)
    if method == "legacy":
        return window / 256.0
    if method == "none":
        return window
    raise ValueError(f"Unsupported normalization method: {method}")


def prepare_live_window(
    window_st_or_cst: np.ndarray,
    apply_filter: bool = True,
    filter_window: int = 5,
    norm: str = "zscore",
    ref_mean: float | None = None,
    ref_std: float | None = None,
) -> np.ndarray:
    """Filter and normalize one CST or subcarrier/time window."""
    window = (
        window_st_or_cst
        if window_st_or_cst.ndim == 3
        else to_cst_tensor(window_st_or_cst)
    )
    if apply_filter and window.shape[-1] >= filter_window:
        window = apply_median_filter(window, window_size=filter_window, time_axis=-1)
    return normalize_csi_window(
        window, method=norm, ref_mean=ref_mean, ref_std=ref_std
    )


def window_csi_amplitudes(
    amplitudes: np.ndarray,
    window_size: int = 30,
    stride: int = 5,
    apply_filter: bool = True,
    filter_window: int = 5,
    norm: str = "zscore",
    layout: str = "cst",
    causal_filter: bool = False,
) -> tuple[list[np.ndarray], list[tuple[int, int]], int]:
    """Create overlapping CST windows and recording-wide reference statistics."""
    if layout != "cst":
        raise ValueError(f"Unsupported layout: {layout}")

    cst = to_cst_tensor(amplitudes).astype(np.float32, copy=False)
    num_packets = cst.shape[-1]
    windows: list[np.ndarray] = []
    frame_ranges: list[tuple[int, int]] = []

    if apply_filter and not causal_filter:
        cst = apply_median_filter(cst, window_size=filter_window, time_axis=-1)
    rec_mean = float(cst.mean())
    rec_std = float(cst.std())

    for start_idx in range(0, num_packets - window_size + 1, stride):
        end_idx = start_idx + window_size
        window = cst[:, :, start_idx:end_idx]
        if apply_filter and causal_filter and window.shape[-1] >= filter_window:
            window = apply_median_filter(
                window, window_size=filter_window, time_axis=-1
            )
        normalized = normalize_csi_window(
            window, method=norm, ref_mean=rec_mean, ref_std=rec_std
        )
        windows.append(normalized.astype(np.float32, copy=False))
        frame_ranges.append((start_idx, end_idx))

    return windows, frame_ranges, num_packets


def window_csi_amplitudes_progressive(
    amplitudes: np.ndarray,
    window_size: int = 30,
    stride: int = 5,
    filter_window: int = 5,
) -> tuple[list[np.ndarray], list[tuple[int, int]], int]:
    """Create windows using the retrained model's progressive raw-prefix z-score."""
    cst = to_cst_tensor(amplitudes).astype(np.float32, copy=False)
    num_packets = cst.shape[-1]
    windows: list[np.ndarray] = []
    frame_ranges: list[tuple[int, int]] = []

    for start_idx in range(0, num_packets - window_size + 1, stride):
        end_idx = start_idx + window_size
        window = cst[:, :, start_idx:end_idx]
        filtered = apply_median_filter(
            window, window_size=filter_window, time_axis=-1
        )
        stats = cst[:, :, max(0, end_idx - 500):end_idx]
        mean = float(stats.mean())
        std = float(stats.std())
        normalized = ((filtered - mean) / (std + 1e-6)).astype(
            np.float32, copy=False
        )
        windows.append(normalized)
        frame_ranges.append((start_idx, end_idx))

    return windows, frame_ranges, num_packets