"""Tests for tools/make_synthetic_replay.py."""

import numpy as np

from esp32_stream.parser import is_supported_format, parse_csi_line, subcarrier_mask
from tools.make_synthetic_replay import generate_synthetic_replay


def test_generate_synthetic_replay_format_rate_and_disturbance(tmp_path):
    log_path = tmp_path / "synthetic_replay.log"
    summary = generate_synthetic_replay(
        log_path,
        quiet_before_s=3.0,
        disturbance_s=1.0,
        quiet_after_s=3.0,
        rate_hz=90.0,
        missing_id_count=3,
        seed=7,
    )

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == summary.packets_written
    assert summary.missing_ids == 3

    packets = [parse_csi_line(line) for line in lines]
    assert all(packet is not None and is_supported_format(packet) for packet in packets)

    timestamps = np.array([packet["local_timestamp"] for packet in packets], dtype=np.int64)
    ids = np.array([packet["id"] for packet in packets], dtype=np.int64)
    intervals = np.diff(timestamps)
    assert np.all(intervals > 0)
    assert np.any(intervals != intervals[0])  # jitter present
    assert np.max(intervals) < 100_000  # below 100 ms gap reset threshold

    effective_pps = (len(timestamps) - 1) * 1_000_000 / (timestamps[-1] - timestamps[0])
    assert 80.0 <= effective_pps <= 95.0
    assert int(np.sum(np.diff(ids) - 1)) == 3

    # Verify quiet -> strong disturbance (~1s) -> quiet amplitude profile and zeroed nulls.
    mask = subcarrier_mask(packets[0], "lltf")
    rel_s = (timestamps - timestamps[0]) / 1_000_000.0
    amps = np.stack([np.abs(packet["lltf"]) for packet in packets], axis=0)
    assert np.all(amps[:, ~mask] == 0.0)

    active_mean = amps[:, mask].mean(axis=1)
    quiet_1 = active_mean[rel_s < 2.8]
    disturbance = active_mean[(rel_s >= 3.05) & (rel_s <= 3.95)]
    quiet_2 = active_mean[rel_s > 4.2]
    assert disturbance.mean() > 5.0 * quiet_1.mean()
    assert disturbance.mean() > 5.0 * quiet_2.mean()
