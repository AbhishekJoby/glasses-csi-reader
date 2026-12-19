import numpy as np
import pytest
import torch

from esp32_stream.normalization import RollingZScoreNormalizer
from inference import FallDetector, StreamingFallTracker
from preprocessing import apply_median_filter, to_cst_tensor
from preprocessing.transforms import window_csi_amplitudes_progressive
from scipy.ndimage import median_filter


def test_median_filter_supports_2d_and_3d_time_axes():
    data_2d = np.arange(35, dtype=np.float32).reshape(7, 5)
    filtered_2d = apply_median_filter(data_2d, window_size=3, time_axis=1)
    assert filtered_2d.shape == data_2d.shape

    data_3d = np.arange(140, dtype=np.float32).reshape(2, 14, 5)
    filtered_3d = apply_median_filter(data_3d, window_size=3, time_axis=-1)
    assert filtered_3d.shape == data_3d.shape


@pytest.mark.parametrize("time_axis", [5, -4])
def test_median_filter_rejects_out_of_range_axis(time_axis):
    with pytest.raises(ValueError, match="out of range"):
        apply_median_filter(np.ones((64, 30)), window_size=5, time_axis=time_axis)


def test_cst_layout_and_rolling_normalizer_synthetic():
    amplitudes = np.arange(64 * 30, dtype=np.float32).reshape(64, 30)
    cst = to_cst_tensor(amplitudes)
    assert cst.shape == (1, 64, 30)

    normalizer = RollingZScoreNormalizer(warmup_frames=100, max_frames=500)
    for index in range(100):
        normalizer.add_frame(np.full((64, 1), float(index), dtype=np.float32))
    filtered = np.ones((1, 64, 30), dtype=np.float32)
    normalized, mean, std = normalizer.normalize(filtered)
    assert normalized.shape == (1, 64, 30)
    assert mean == pytest.approx(49.5)
    assert std > 0


def test_progressive_normalization_matches_export_reference_formula():
    rng = np.random.default_rng(123)
    amplitudes = rng.normal(size=(64, 500, 1)).astype(np.float32)
    windows, frame_ranges, frame_count = window_csi_amplitudes_progressive(
        amplitudes,
        window_size=30,
        stride=5,
        filter_window=5,
    )
    cst = amplitudes.transpose(2, 0, 1)
    for index, (start, end) in enumerate(frame_ranges[:10]):
        filtered = median_filter(
            cst[:, :, start:end],
            size=(1, 1, 5),
            mode="nearest",
        )
        stats = cst[:, :, max(0, end - 500):end]
        expected = (filtered - stats.mean()) / (stats.std() + 1e-6)
        np.testing.assert_allclose(windows[index], expected, rtol=0, atol=0)
    assert frame_count == 500


def test_streaming_tracker_alert_starts_once_per_streak():
    tracker = StreamingFallTracker(
        min_consecutive_fall_windows=3,
        streak_prob_threshold=0.85,
    )
    states = [tracker.update(True, 0.90) for _ in range(3)]
    assert states[-1]["alert_triggered"]
    tracker.update(False, 0.1)
    assert tracker.consecutive_falls == 0


def test_v1_checkpoint_loads_and_predicts_synthetic_window():
    from pathlib import Path

    checkpoint = Path("checkpoints/esp32_fall_model.pth")
    if not checkpoint.is_file():
        pytest.skip("v1 checkpoint is not present")
    detector = FallDetector(
        checkpoint_path=str(checkpoint),
        device="cpu",
        fall_prob_threshold=0.75,
    )
    window = np.random.default_rng(42).normal(
        size=(1, 64, 30)
    ).astype(np.float32)
    is_fall, fall_prob = detector.predict_window(window)
    assert isinstance(is_fall, bool)
    assert 0 <= fall_prob <= 1
