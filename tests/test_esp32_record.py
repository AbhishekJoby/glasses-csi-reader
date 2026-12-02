"""Integration tests for CSI replay recordings."""

import json
import math
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

from esp32_stream.parser import PARSER_VERSION, parse_csi_line, subcarrier_mask
from esp32_stream.reader import CSIReplay, ReaderStats
from esp32_stream.record import record_stream

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_LOG = PROJECT_ROOT / "samples" / "esp32s3_raw.log"


def _dataset(recording, name):
    dataset = recording[name]
    assert isinstance(dataset, h5py.Dataset)
    return dataset


def _sample_packets(limit=None):
    packets = []
    with SAMPLE_LOG.open("r", encoding="utf-8", errors="replace") as log_file:
        for line in log_file:
            if line.startswith("CSI_DATA,"):
                packet = parse_csi_line(line)
                if packet is not None:
                    packets.append(packet)
                    if limit is not None and len(packets) == limit:
                        break
    return packets


def _make_line(values, *, packet_id=1, sig_mode=0, bandwidth=0, timestamp=1_000_000):
    fields = [
        "CSI_DATA",
        str(packet_id),
        "1a:00:00:00:00:00",
        "-50",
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
    return ",".join(fields) + "," + json.dumps(json.dumps(values, separators=(",", ":")))


class _FinishedThread:
    def is_alive(self) -> bool:
        return False


class _InterruptingStream:
    def __init__(self, packets):
        self._packets = iter(packets)
        self._stats = ReaderStats()
        self._received = 0
        self.thread = _FinishedThread()
        self.stopped = False

    @property
    def stats(self):
        return self._stats.snapshot()

    def start(self):
        return self

    def get(self, timeout=None):
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must be nonnegative")
        if self._received == 2:
            raise KeyboardInterrupt
        packet = next(self._packets)
        self._received += 1
        self._stats.record_packet(packet, received_at=float(self._received))
        return packet

    def stop(self):
        self.stopped = True


def test_record_replay_creates_contract_and_main_preview(tmp_path):
    output_path = tmp_path / "sample_recording.h5"
    image_path = tmp_path / "preview.png"
    result = record_stream(
        CSIReplay(SAMPLE_LOG, queue_size=8192),
        output_path,
        segment="lltf",
        source="replay",
        label="sample validation",
    )

    packets = _sample_packets(limit=3)
    mask = subcarrier_mask(packets[0], "lltf")
    assert mask is not None
    expected_amplitudes = np.column_stack(
        [np.abs(packet["lltf"][mask]) for packet in packets]
    )

    with h5py.File(output_path, "r") as recording:
        csi_amps = _dataset(recording, "CSI_amps")
        timestamps = _dataset(recording, "timestamps")[...]
        assert csi_amps.shape == (52, 2234)
        assert csi_amps.dtype == np.float32
        assert timestamps.shape == (2234,)
        assert _dataset(recording, "rssi").shape == (2234,)
        assert _dataset(recording, "channel").shape == (2234,)
        assert _dataset(recording, "sequence_id").shape == (2234,)
        assert _dataset(recording, "noise_floor").shape == (2234,)
        assert timestamps[0] == 0
        assert np.all(np.diff(timestamps) > 0)
        np.testing.assert_allclose(csi_amps[:, :3], expected_amplitudes)

        attrs = recording.attrs
        assert attrs["packets_valid"] == 2234
        assert attrs["packets_skipped_unsupported"] == 0
        assert attrs["id_gaps"] == 384
        assert attrs["total_missing_ids"] == 491
        assert attrs["median_interval_us"] == 11008
        assert attrs["max_interval_us"] == 55023
        assert attrs["segment"] == "lltf"
        assert attrs["parser_version"] == PARSER_VERSION
        assert attrs["source"] == "replay"
        assert attrs["label"] == "sample validation"
        assert not bool(attrs["interrupted"])
        assert attrs["start_wall_clock_time"]
        effective_pps = attrs["effective_pps"]
        assert isinstance(effective_pps, (int, float, np.integer, np.floating))
        assert math.isclose(float(effective_pps), 74.5974352579, abs_tol=1e-8)

    completed = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "main.py"),
            "--file",
            str(output_path),
            "--output-image",
            str(image_path),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Recording:" in completed.stdout
    assert image_path.is_file()
    assert result.packets_valid == 2234
    assert result.packets_skipped_unsupported == 0


def test_record_len_128_lltf_without_fixed_384_assumption(tmp_path):
    line = _make_line([value for _ in range(64) for value in (3, 4)])
    replay_path = tmp_path / "lltf_only.log"
    replay_path.write_text(line + "\n", encoding="utf-8")
    output_path = tmp_path / "lltf_only.h5"

    result = record_stream(
        CSIReplay(replay_path),
        output_path,
        segment="lltf",
        source="replay",
    )

    with h5py.File(output_path, "r") as recording:
        assert _dataset(recording, "CSI_amps").shape == (52, 1)
        assert _dataset(recording, "timestamps").shape == (1,)
        assert recording.attrs["packets_valid"] == 1
    assert result.packets_valid == 1


def test_missing_selected_segment_is_skipped_and_counted(tmp_path):
    line = _make_line([3, 4] * 64, sig_mode=0, bandwidth=0)
    replay_path = tmp_path / "non_ht.log"
    replay_path.write_text(line + "\n", encoding="utf-8")
    output_path = tmp_path / "htltf_empty.h5"

    result = record_stream(
        CSIReplay(replay_path),
        output_path,
        segment="htltf",
        source="replay",
    )

    with h5py.File(output_path, "r") as recording:
        assert _dataset(recording, "CSI_amps").shape == (0, 0)
        assert recording.attrs["packets_valid"] == 0
        assert recording.attrs["packets_skipped_unsupported"] == 1
    assert result.packets_skipped_unsupported == 1


def test_interrupted_recording_is_finalized(tmp_path):
    packets = _sample_packets(limit=3)
    stream = _InterruptingStream(packets)
    output_path = tmp_path / "interrupted.h5"

    result = record_stream(
        stream,
        output_path,
        segment="lltf",
        source="live",
    )

    with h5py.File(output_path, "r") as recording:
        assert _dataset(recording, "CSI_amps").shape == (52, 2)
        assert _dataset(recording, "timestamps").shape == (2,)
        assert recording.attrs["packets_valid"] == 2
        assert bool(recording.attrs["interrupted"])
    assert stream.stopped
    assert result.interrupted
    assert result.packets_valid == 2
