"""Headless tests for the ESP32 CSI viewer."""

import json
import queue
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg", force=True)

from esp32_stream.parser import parse_csi_line
from esp32_stream.reader import CSIReplay, ReaderStatsSnapshot
from esp32_stream.viewer import (
    CSILiveViewer,
    RollingPacketBuffer,
    compute_motion_energy,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _line(packet_id, values, timestamp, *, sig_mode=0, bandwidth=0, rssi=-50):
    fields = [
        "CSI_DATA",
        str(packet_id),
        "1a:00:00:00:00:00",
        str(rssi),
        "11",
        str(sig_mode),
        "0",
        str(bandwidth),
        "1",
        "1",
        "0",
        "0",
        "0",
        "0",
        "-97",
        "0",
        "11",
        "2",
        str(timestamp),
        "0",
        "47",
        "1",
        str(len(values)),
        "0",
    ]
    return ",".join(fields) + "," + json.dumps(
        json.dumps(values, separators=(",", ":"))
    )


def _lltf_packet(packet_id, timestamp, amplitude, rssi=-50):
    values = [value for _ in range(64) for value in (0, amplitude)]
    return parse_csi_line(_line(packet_id, values, timestamp, rssi=rssi))


def test_ring_buffer_overwrites_oldest_and_prunes_by_time():
    buffer = RollingPacketBuffer(subcarrier_count=2, capacity=2)
    buffer.append(0.0, np.array([1, 2]), -50)
    buffer.append(1.0, np.array([3, 4]), -51)
    buffer.append(2.0, np.array([5, 6]), -52)

    timestamps, amplitudes, rssi = buffer.snapshot()
    assert buffer.overflow_count == 1
    np.testing.assert_array_equal(timestamps, [1.0, 2.0])
    np.testing.assert_array_equal(amplitudes, [[3, 5], [4, 6]])
    np.testing.assert_array_equal(rssi, [-51, -52])

    buffer.prune_before(2.0)
    timestamps, _, _ = buffer.snapshot()
    np.testing.assert_array_equal(timestamps, [2.0])


def test_motion_energy_matches_hand_computed_subcarrier_standard_deviation():
    amplitudes = np.array(
        [
            [0.0, 2.0, 0.0, 4.0],
            [10.0, 10.0, 10.0, 12.0],
        ]
    )
    timestamps = np.array([0.0, 0.2, 0.6, 0.8])

    centers, energy = compute_motion_energy(amplitudes, timestamps, bin_seconds=0.5)

    np.testing.assert_allclose(centers, [0.25, 0.75])
    np.testing.assert_allclose(energy, [0.5, 1.5])


def test_replay_updates_heatmap_and_trace_artists(tmp_path):
    log_path = tmp_path / "viewer.log"
    lines = [
        _line(index, [value for _ in range(64) for value in (0, amplitude)],
              1_000_000 + index * 100_000, rssi=-40 - index)
        for index, amplitude in enumerate((2, 4, 6, 8), start=1)
    ]
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    stream = CSIReplay(log_path, queue_size=16)
    viewer = CSILiveViewer(stream, window_seconds=2, source="REPLAY")

    viewer.start()
    deadline = time.monotonic() + 2
    while stream.thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.005)
    for frame in range(3):
        viewer.update(frame)
        viewer.figure.canvas.draw()

    assert viewer.buffer is not None
    assert viewer.buffer.size == 4
    assert viewer.heatmap is not None
    assert viewer.heatmap.get_array().shape == (52, 100)
    assert len(viewer.trace_line.get_xdata()) == 4
    np.testing.assert_allclose(viewer.trace_line.get_ydata(), [2, 4, 6, 8])
    assert viewer.trace_axes.get_ylim()[1] > 8
    assert len(viewer.rssi_line.get_ydata()) == 4
    assert viewer.rssi_axes.get_ylim()[0] < -44
    assert len(viewer.energy_line.get_ydata()) == 1
    assert viewer.status_artist.get_text().find("REPLAY") >= 0
    viewer.close()
    assert not stream.thread.is_alive()


class _ThreadState:
    def is_alive(self):
        return False


class _QueuedStream:
    def __init__(self, packets):
        self._packets = queue.Queue()
        for packet in packets:
            self._packets.put(packet)
        self.thread = _ThreadState()
        self._stats = ReaderStatsSnapshot(
            lines_read=len(packets),
            valid_csi=len(packets),
            malformed=0,
            non_csi=0,
            id_gaps=0,
            id_gap_events=0,
            longest_id_gap=0,
            id_wraps=0,
            queue_drops=0,
            unsupported_formats=0,
            packets_per_second=10.0,
        )
        self.status = "replaying"
        self.stopped = False

    @property
    def stats(self):
        return self._stats

    def start(self):
        return self

    def stop(self):
        self.stopped = True

    def get(self, timeout=None):
        return self._packets.get(timeout=timeout)


def test_pause_keeps_reader_running_and_resume_drains_queue():
    packets = [_lltf_packet(1, 1_000_000, 3), _lltf_packet(2, 1_100_000, 4)]
    stream = _QueuedStream(packets)
    viewer = CSILiveViewer(stream, source="REPLAY")
    viewer.start()

    viewer._on_key(type("Event", (), {"key": " "})())
    viewer.update(0)
    assert viewer.paused
    assert viewer.buffer is None
    assert not stream.stopped

    viewer._on_key(type("Event", (), {"key": " "})())
    assert not viewer.paused
    viewer.update(1)
    assert viewer.buffer is not None
    assert viewer.buffer.size == 2
    viewer.close()
    assert stream.stopped


def test_warning_is_visible_when_packets_lack_selected_segment():
    unsupported_for_htltf = parse_csi_line(
        _line(1, [value for _ in range(64) for value in (0, 3)], 1_000_000)
    )
    stream = _QueuedStream([unsupported_for_htltf])
    viewer = CSILiveViewer(stream, segment="htltf")
    viewer.start()
    viewer.update(0)

    assert viewer.warning_artist.get_text().startswith("1 packet(s) lacked")
    viewer.close()


def _stream_with_link(bytes_per_second, baud):
    from dataclasses import replace

    stream = _QueuedStream([_lltf_packet(1, 1_000_000, 3)])
    stream._stats = replace(stream._stats, bytes_per_second=bytes_per_second)
    stream.baud = baud
    return stream


def test_status_shows_serial_throughput_and_saturation_warning():
    # The sample log carried 92.3 kB/s on a 921600-baud (92.16 kB/s) link.
    viewer = CSILiveViewer(_stream_with_link(92_300, 921_600))
    viewer.start()
    viewer.update(0)

    assert "92.3 kB/s (100% of link)" in viewer.status_artist.get_text()
    assert viewer.warning_artist.get_text().startswith("Serial link at 100%")
    viewer.close()


def test_no_saturation_warning_with_lltf_only_throughput():
    # About 400 B per LLTF-only line at 100 packets/s.
    viewer = CSILiveViewer(_stream_with_link(40_000, 921_600))
    viewer.start()
    viewer.update(0)

    assert "40.0 kB/s (43% of link)" in viewer.status_artist.get_text()
    assert viewer.warning_artist.get_text() == ""
    viewer.close()


def test_fixed_time_bins_leave_missing_bins_empty():
    from esp32_stream.viewer import bin_amplitudes_by_time

    binned = bin_amplitudes_by_time(
        np.array([0.0, 0.5, 1.0]),
        np.array([[1.0, 3.0, 5.0]]),
        window_seconds=1,
        bins_per_second=4,
    )

    assert binned.shape == (1, 4)
    assert binned[0, 0] == 1
    assert np.isnan(binned[0, 1])
    assert binned[0, 2] == 3
    assert binned[0, 3] == 5
