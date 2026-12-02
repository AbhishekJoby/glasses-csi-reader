"""Plotting helpers for CSI preprocessing."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_filter_comparison(
    before_db: np.ndarray,
    after_db: np.ndarray,
    output_path: Path,
    source_name: str,
    subcarrier: int,
    window_size: int,
) -> None:
    """Save a before/after median-filter comparison for one subcarrier."""
    if before_db.ndim != 1 or after_db.ndim != 1:
        raise ValueError("Expected one-dimensional subcarrier traces")
    if before_db.shape != after_db.shape:
        raise ValueError("Before and after traces must have matching shapes")

    fig, ax = plt.subplots(figsize=(10, 5))
    time_samples = np.arange(before_db.size)
    ax.plot(time_samples, before_db, label="Before filtering", alpha=0.7)
    ax.plot(time_samples, after_db, label="After filtering", linewidth=1.5)
    ax.set_title(
        f"{source_name}: subcarrier {subcarrier}, median window {window_size}"
    )
    ax.set_xlabel("Time sample")
    ax.set_ylabel("Amplitude (dB)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
