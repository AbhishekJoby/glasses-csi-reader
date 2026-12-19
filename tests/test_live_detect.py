import numpy as np
import pytest

from esp32_stream.live_detect import (
    IncrementalCausalResampler,
    LiveFallDetector,
)


def _packet(timestamp, value):
    csi = (np.ones(64, dtype=np.float32) * value).astype(np.complex64)
    return {
        "local_timestamp": timestamp,
        "lltf": csi,
    }


class StubDetector:
    def __init__(self, is_fall=False, fall_prob=0.1):
        self.is_fall = is_fall
        self.fall_prob = fall_prob

    def predict_window(self, window, **kwargs):
        return self.is_fall, self.fall_prob


def test_resampler_matches_linear_interpolation():
    resampler = IncrementalCausalResampler()
    emitted, grid = resampler.add_frame(0, np.zeros(64, dtype=np.float32))
    assert len(emitted) == 1
    emitted, grid = resampler.add_frame(
        10_000, np.ones(64, dtype=np.float32) * 10
    )
    np.testing.assert_allclose(emitted[0], 10)
    assert grid == [10_000.0]


def test_resampler_timestamp_wrap_and_gap_reset():
    resampler = IncrementalCausalResampler(max_gap_us=100_000)
    resampler.add_frame((1 << 32) - 10_000, np.zeros(64, dtype=np.float32))
    emitted, _ = resampler.add_frame(0, np.ones(64, dtype=np.float32))
    assert emitted
    before = resampler.gap_resets
    resampler.add_frame(200_001, np.ones(64, dtype=np.float32) * 2)
    assert resampler.gap_resets > before


def test_live_scores_once_per_five_grid_frames():
    detector = StubDetector()
    live = LiveFallDetector(detector=detector)
    for i in range(200):
        live.add_packet(_packet(i * 10_000, i))
    assert live.total_windows == 21


def test_live_gap_reset_and_backwards_timestamp():
    detector = StubDetector()
    live = LiveFallDetector(detector=detector)
    live.add_packet(_packet(0, 1))
    live.add_packet(_packet(200_001, 2))
    assert live.resets == 1
    live.add_packet(_packet(100, 3))
    assert live.resampler.gap_resets == 1
    assert live.add_packet(_packet(50, 4)) is None


def test_one_alert_started_per_streak():
    detector = StubDetector(is_fall=True, fall_prob=0.90)
    live = LiveFallDetector(
        detector=detector,
        min_streak=8,
        streak_mean_threshold=0.85,
    )
    states = []
    for i in range(200):
        state = live.add_packet(_packet(i * 10_000, i))
        if state is not None:
            states.append(state)
    started = [state for state in states if state.get("alert_started")]
    assert len(started) == 1
