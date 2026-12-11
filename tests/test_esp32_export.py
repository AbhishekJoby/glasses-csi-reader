"""Synthetic tests for exporting ESP32 recordings into CSI-Bench clips."""

import csv
import json
import logging
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest

from esp32_stream.export import (
    EventInterval,
    _NULL_CHANNEL_INDICES,
    _load_events,
    export_recordings,
)
from esp32_stream.parser import _NULL_SUBCARRIER_INDICES


def _write_recording(
    path: Path,
    *,
    duration_s: float = 10,
    rate: float = 90,
    gap: tuple[float, float] | None = None,
    timestamp_dataset: str = "timestamps",
    start_wall_clock_time: str = "2026-01-01T00:00:00+00:00",
) -> None:
    packet_indices = np.arange(int(duration_s * rate) + 1)
    timestamps_us = np.rint(packet_indices * 1_000_000 / rate).astype(np.int64)
    if gap is not None:
        keep = (timestamps_us < gap[0] * 1_000_000) | (
            timestamps_us > gap[1] * 1_000_000
        )
        timestamps_us = timestamps_us[keep]

    packet_times_s = timestamps_us.astype(np.float64) / 1_000_000
    active_values = (
        np.arange(1, 53, dtype=np.float32)[:, np.newaxis] * 100
        + 2 * packet_times_s[np.newaxis, :]
    )
    with h5py.File(path, "w") as recording:
        recording.create_dataset("CSI_amps", data=active_values)
        recording.create_dataset(timestamp_dataset, data=timestamps_us)
        recording.create_dataset(
            "rssi", data=np.full(timestamps_us.size, -48, dtype=np.int16)
        )
        recording.attrs["label"] = "synthetic recording"
        recording.attrs["effective_pps"] = 90.0
        recording.attrs["total_missing_ids"] = 3
        recording.attrs["start_wall_clock_time"] = start_wall_clock_time


def _export(source, output, **kwargs):
    return export_recordings([source], output, **kwargs)


def _read_metadata(output):
    with (output / "metadata" / "sample_metadata.csv").open(
        "r", encoding="utf-8", newline=""
    ) as metadata_file:
        return list(csv.DictReader(metadata_file))


def test_exports_resampled_values_and_indexes_at_about_ten_percent(tmp_path):
    source = tmp_path / "synthetic.h5"
    _write_recording(source)
    output = tmp_path / "dataset"

    summary = _export(
        source,
        output,
        class_name="Fall",
        env="E01",
        split="train",
        notes="Sender at sofa; receiver on shelf",
    )

    assert summary.accepted_clips == 2
    assert summary.rejected_clips == 0
    assert summary.interpolated_fractions == pytest.approx((0.1, 0.1), abs=0.005)
    first_path, second_path = summary.output_paths
    assert first_path.name == "session_1__freq64.h5"
    assert second_path.name == "session_2__freq64.h5"
    with h5py.File(first_path, "r") as output_file:
        assert list(output_file.keys()) == ["CSI_amps"]
        dataset = output_file["CSI_amps"]
        assert dataset.shape == (64, 500, 1)
        assert dataset.dtype == np.float32
        assert len(dataset.attrs) == 0
        np.testing.assert_array_equal(dataset[list(_NULL_CHANNEL_INDICES), :, :], 0)
        np.testing.assert_allclose(dataset[6, 123, 0], 100 + 2 * 1.23, atol=1e-4)
        np.testing.assert_allclose(dataset[7, 123, 0], 200 + 2 * 1.23, atol=1e-4)
        np.testing.assert_allclose(dataset[33, 123, 0], 2700 + 2 * 1.23, atol=1e-4)
        np.testing.assert_allclose(dataset[58, 123, 0], 5200 + 2 * 1.23, atol=1e-4)

    metadata = _read_metadata(output)
    assert metadata == [
        {
            "id": "session_1__freq64",
            "device": "ESP32",
            "file_path": "act_Fall/env_E01/device_ESP32/session_1__freq64.h5",
        },
        {
            "id": "session_2__freq64",
            "device": "ESP32",
            "file_path": "act_Fall/env_E01/device_ESP32/session_2__freq64.h5",
        },
    ]
    assert json.loads((output / "splits" / "train_id.json").read_text()) == [
        "session_1__freq64",
        "session_2__freq64",
    ]
    assert json.loads((output / "splits" / "val_id.json").read_text()) == []
    assert json.loads((output / "splits" / "test_id.json").read_text()) == []
    manifest = json.loads(
        (output / "act_Fall" / "env_E01" / "manifest.json").read_text()
    )
    assert manifest["session_1__freq64.h5"]["interpolated_frame_fraction"] == pytest.approx(
        0.1, abs=0.005
    )
    assert manifest["session_1__freq64.h5"]["split"] == "train"


def test_event_interval_starts_at_snapped_time_and_classifies_without_default(
    tmp_path,
):
    source = tmp_path / "event.h5"
    _write_recording(source, duration_s=20, timestamp_dataset="local_timestamp")
    output = tmp_path / "events"

    summary = _export(
        source,
        output,
        class_name=None,
        env="E02",
        split="test",
        events=[EventInterval(11.3, 16.3, "Fall")],
    )

    assert summary.accepted_clips == 1
    assert summary.rejected_clips == 0
    assert summary.output_paths[0].parts[-4:] == (
        "act_Fall",
        "env_E02",
        "device_ESP32",
        "session_1__freq64.h5",
    )
    manifest = json.loads(
        (output / "act_Fall" / "env_E02" / "manifest.json").read_text()
    )
    assert manifest["session_1__freq64.h5"]["start_offset_s"] == pytest.approx(11.3)
    assert json.loads((output / "splits" / "test_id.json").read_text()) == [
        "session_1__freq64"
    ]


def test_clipping_restarts_at_first_valid_frame_after_gap(tmp_path):
    source = tmp_path / "gap.h5"
    _write_recording(source, duration_s=15, gap=(2.4, 2.6))
    output = tmp_path / "gap-dataset"

    summary = _export(
        source,
        output,
        class_name="Nonfall",
        env="E03",
        split="train",
    )

    assert summary.accepted_clips == 2
    assert summary.rejected_clips == 1
    manifest = json.loads(
        (output / "act_Nonfall" / "env_E03" / "manifest.json").read_text()
    )
    offsets = [
        manifest[path.name]["start_offset_s"] for path in summary.output_paths
    ]
    assert offsets[0] >= 2.6
    assert offsets[1] - offsets[0] == pytest.approx(5.0)


def test_event_intervals_without_clips_warn_for_short_and_gapped_windows(
    tmp_path, caplog
):
    source = tmp_path / "intervals.h5"
    _write_recording(source, duration_s=10, gap=(2.4, 2.6))

    with caplog.at_level(logging.WARNING):
        summary = _export(
            source,
            tmp_path / "interval-warnings",
            class_name=None,
            env="E04",
            split="train",
            events=[
                EventInterval(0, 5, "Fall"),
                EventInterval(5, 9, "Nonfall"),
            ],
        )

    assert summary.accepted_clips == 0
    messages = [record.getMessage() for record in caplog.records]
    assert any("interval is too short" in message for message in messages)
    assert any("gap intersects" in message for message in messages)


def test_ids_continue_across_classes_and_source_cannot_cross_splits(tmp_path):
    first = tmp_path / "first.h5"
    second = tmp_path / "second.h5"
    renamed_copy = tmp_path / "renamed-copy.h5"
    _write_recording(first, duration_s=5, start_wall_clock_time="capture-one")
    _write_recording(second, duration_s=5, start_wall_clock_time="capture-two")
    shutil.copyfile(second, renamed_copy)
    output = tmp_path / "indexed"

    first_summary = _export(
        first,
        output,
        class_name="Nonfall",
        env="E05",
        split="train",
        start_id=40,
    )
    second_summary = _export(
        second,
        output,
        class_name="Fall",
        env="E05",
        split="train",
    )

    assert first_summary.output_paths[0].name == "session_40__freq64.h5"
    assert second_summary.output_paths[0].name == "session_41__freq64.h5"
    rows = _read_metadata(output)
    assert [row["id"] for row in rows] == [
        "session_40__freq64",
        "session_41__freq64",
    ]
    assert json.loads((output / "splits" / "train_id.json").read_text()) == [
        "session_40__freq64",
        "session_41__freq64",
    ]

    before_metadata = (output / "metadata" / "sample_metadata.csv").read_bytes()
    with pytest.raises(ValueError, match="already appears in split 'train'"):
        _export(
            renamed_copy,
            output,
            class_name="Fall",
            env="E06",
            split="val",
        )
    assert (output / "metadata" / "sample_metadata.csv").read_bytes() == before_metadata
    assert not (output / "act_Fall" / "env_E06").exists()


def test_explicit_id_collision_fails_before_writing(tmp_path):
    first = tmp_path / "first.h5"
    second = tmp_path / "second.h5"
    _write_recording(first, duration_s=5, start_wall_clock_time="first")
    _write_recording(second, duration_s=5, start_wall_clock_time="second")
    output = tmp_path / "collision"
    _export(
        first,
        output,
        class_name="Fall",
        env="E07",
        split="train",
        start_id=12,
    )
    original_metadata = (output / "metadata" / "sample_metadata.csv").read_bytes()

    with pytest.raises(FileExistsError, match="Session ID 12"):
        _export(
            second,
            output,
            class_name="Nonfall",
            env="E08",
            split="val",
            start_id=12,
        )

    assert (output / "metadata" / "sample_metadata.csv").read_bytes() == original_metadata
    assert not (output / "act_Nonfall" / "env_E08").exists()


def test_rejects_bad_environment_and_class_with_events(tmp_path):
    source = tmp_path / "validation.h5"
    _write_recording(source, duration_s=5)

    with pytest.raises(ValueError, match="E followed by"):
        _export(
            source,
            tmp_path / "bad-env",
            class_name="Fall",
            env="FallRoom",
            split="train",
        )
    with pytest.raises(ValueError, match="must not be specified with events"):
        _export(
            source,
            tmp_path / "class-and-events",
            class_name="Fall",
            env="E09",
            split="train",
            events=[EventInterval(0, 5, "Fall")],
        )


def test_cli_events_file_accepts_class_per_interval(tmp_path):
    events_file = tmp_path / "events.json"
    events_file.write_text(
        json.dumps([{"start_s": 0, "end_s": 5, "class": "Fall"}]),
        encoding="utf-8",
    )
    assert _load_events(events_file) == [EventInterval(0, 5, "Fall")]


def test_null_channel_indices_match_parser_lltf_mask():
    assert _NULL_CHANNEL_INDICES == _NULL_SUBCARRIER_INDICES[("lltf", 64)]
