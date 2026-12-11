"""Synthetic tests for exporting ESP32 recordings into CSI-Bench clips."""

import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

from esp32_stream.export import _NULL_CHANNEL_INDICES
from esp32_stream.parser import _NULL_SUBCARRIER_INDICES

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _write_recording(path, timestamps_us, *, rssi=None, timestamp_dataset="timestamps"):
    sample_count = timestamps_us.size
    amplitudes = np.arange(1, 53, dtype=np.float32)[:, np.newaxis]
    amplitudes = np.repeat(amplitudes, sample_count, axis=1)
    with h5py.File(path, "w") as recording:
        recording.create_dataset("CSI_amps", data=amplitudes)
        recording.create_dataset(timestamp_dataset, data=timestamps_us)
        recording.create_dataset(
            "rssi",
            data=np.full(sample_count, -48, dtype=np.int16)
            if rssi is None
            else rssi,
        )
        recording.attrs["label"] = "synthetic recording"
        recording.attrs["effective_pps"] = 90.0
        recording.attrs["total_missing_ids"] = 3
    return amplitudes


def test_export_cli_resamples_gaps_and_never_overwrites(tmp_path):
    timestamps_us = np.arange(1500, dtype=np.int64) * 10_000
    timestamps_us[1::2] += 1_000
    timestamps_us = np.delete(timestamps_us, np.arange(243, 252))
    source = tmp_path / "synthetic.h5"
    source_amplitudes = _write_recording(source, timestamps_us)
    output_dir = tmp_path / "dataset"

    command = [
        sys.executable,
        "-m",
        "esp32_stream.export",
        str(source),
        "--out",
        str(output_dir),
        "--class",
        "Fall",
        "--env",
        "Lab",
        "--start-id",
        "400",
        "--notes",
        "synthetic test",
    ]
    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    output_dir_for_class = output_dir / "act_Fall" / "env_Lab"
    device_dir = output_dir_for_class / "device_ESP32"
    outputs = sorted(device_dir.glob("*.h5"))
    assert [path.name for path in outputs] == [
        "session_400__freq64.h5",
        "session_401__freq64.h5",
    ]
    assert "Accepted clips: 2; rejected clips: 1" in completed.stdout
    assert "interpolated frames" in completed.stdout
    assert "WARNING:" in completed.stderr

    for output_path in outputs:
        with h5py.File(output_path, "r") as output_file:
            assert list(output_file.keys()) == ["CSI_amps"]
            dataset = output_file["CSI_amps"]
            assert dataset.shape == (64, 500, 1)
            assert dataset.dtype == np.float32
            assert len(dataset.attrs) == 0
            np.testing.assert_array_equal(
                dataset[list(_NULL_CHANNEL_INDICES), :, :], 0
            )
            assert np.all(dataset[_ACTIVE_CHANNELS, :, :] > 0)
    assert np.array_equal(
        source_amplitudes,
        np.repeat(
            np.arange(1, 53, dtype=np.float32)[:, np.newaxis],
            timestamps_us.size,
            axis=1,
        ),
    )

    manifest_path = output_dir_for_class / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert set(manifest) == {path.name for path in outputs}
    assert manifest[outputs[0].name]["source_recording"] == str(source.resolve())
    assert manifest[outputs[0].name]["source_attrs"] == {
        "label": "synthetic recording",
        "effective_pps": 90.0,
        "total_missing_ids": 3,
    }
    assert manifest[outputs[0].name]["mean_rssi"] == -48.0
    assert manifest[outputs[0].name]["notes"] == "synthetic test"

    original_bytes = outputs[0].read_bytes()
    collision = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert collision.returncode != 0
    assert "Refusing to overwrite existing output" in collision.stderr
    assert outputs[0].read_bytes() == original_bytes

    append_command = command.copy()
    append_command[append_command.index("400")] = "402"
    subprocess.run(
        append_command,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    updated_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert set(updated_manifest) == {
        "session_400__freq64.h5",
        "session_401__freq64.h5",
        "session_402__freq64.h5",
        "session_403__freq64.h5",
    }


def test_events_route_clips_to_interval_classes_and_append_manifests(tmp_path):
    timestamps_us = np.arange(201, dtype=np.int64) * 10_000
    source = tmp_path / "events.h5"
    _write_recording(source, timestamps_us, timestamp_dataset="local_timestamp")
    event_path = tmp_path / "events.json"
    event_path.write_text(
        json.dumps(
            [
                {"start_s": 0, "end_s": 1, "class": "Nonfall"},
                {"start_s": 1, "end_s": 2, "class": "Fall"},
            ]
        ),
        encoding="utf-8",
    )
    output_dir = tmp_path / "event-dataset"
    command = [
        sys.executable,
        "-m",
        "esp32_stream.export",
        str(source),
        "--out",
        str(output_dir),
        "--class",
        "Fall",
        "--env",
        "Lab",
        "--clip-frames",
        "100",
        "--events",
        str(event_path),
    ]

    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    nonfall_dir = output_dir / "act_Nonfall" / "env_Lab"
    fall_dir = output_dir / "act_Fall" / "env_Lab"
    assert (nonfall_dir / "device_ESP32" / "session_1__freq64.h5").is_file()
    assert (fall_dir / "device_ESP32" / "session_2__freq64.h5").is_file()
    assert set(json.loads((nonfall_dir / "manifest.json").read_text())) == {
        "session_1__freq64.h5"
    }
    assert set(json.loads((fall_dir / "manifest.json").read_text())) == {
        "session_2__freq64.h5"
    }


def test_null_channel_indices_are_parser_lltf_mask_indices():
    assert _NULL_CHANNEL_INDICES == _NULL_SUBCARRIER_INDICES[("lltf", 64)]


_ACTIVE_CHANNELS = np.setdiff1d(
    np.arange(64), np.asarray(_NULL_CHANNEL_INDICES, dtype=np.intp)
)
