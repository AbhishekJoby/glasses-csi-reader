"""Synthetic tests for exporting ESP32 recordings into CSI-Bench clips."""

import csv
import json
import logging
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pytest

from esp32_stream import export as export_module
from esp32_stream.export import (
    EventInterval,
    _NULL_CHANNEL_INDICES,
    _load_events,
    export_recordings,
    main as export_main,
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


def test_concurrent_exports_serialize_and_lock_timeout_errors(tmp_path):
    first = tmp_path / "rec_a.h5"
    second = tmp_path / "rec_b.h5"
    _write_recording(first, duration_s=10, start_wall_clock_time="ts-a")
    _write_recording(second, duration_s=10, start_wall_clock_time="ts-b")
    output = tmp_path / "concurrent"

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(
            _export,
            first,
            output,
            class_name="Fall",
            env="E01",
            split="train",
            person="P01",
        )
        f2 = pool.submit(
            _export,
            second,
            output,
            class_name="Nonfall",
            env="E02",
            split="train",
            person="P02",
        )
        s1 = f1.result()
        s2 = f2.result()

    all_ids = [p.stem for p in (*s1.output_paths, *s2.output_paths)]
    assert sorted(all_ids) == [
        "session_1__freq64",
        "session_2__freq64",
        "session_3__freq64",
        "session_4__freq64",
    ]
    rows = _read_metadata(output)
    assert sorted(row["id"] for row in rows) == sorted(all_ids)
    assert sorted(json.loads((output / "splits" / "train_id.json").read_text())) == sorted(
        all_ids
    )

    # Held lock file raises a clear TimeoutError instead of proceeding concurrently.
    lock_file = output / ".export.lock"
    lock_file.write_text('{"pid": 99999}', encoding="utf-8")
    third = tmp_path / "rec_c.h5"
    _write_recording(third, duration_s=5, start_wall_clock_time="ts-c")
    with pytest.raises(TimeoutError, match=r"\.export\.lock.*held"):
        _export(
            third,
            output,
            class_name="Fall",
            env="E01",
            split="train",
            lock_timeout_s=0.1,
        )


def test_atomic_writes_recover_interrupted_commit_and_detect_orphan_h5(
    tmp_path, monkeypatch
):
    first = tmp_path / "first.h5"
    second = tmp_path / "second.h5"
    _write_recording(first, duration_s=5, start_wall_clock_time="rec-1")
    _write_recording(second, duration_s=5, start_wall_clock_time="rec-2")
    output = tmp_path / "atomic"

    # Crash midway through atomic os.replace loop (after HDF5 replaced, before CSV replaced).
    real_replace = os.replace
    calls = {"count": 0}

    def flaky_replace(src, dst):
        calls["count"] += 1
        if Path(dst).name == "sample_metadata.csv":
            raise OSError("simulated power loss before CSV replace")
        return real_replace(src, dst)

    monkeypatch.setattr(export_module.os, "replace", flaky_replace)
    with pytest.raises(OSError, match="simulated power loss"):
        _export(first, output, class_name="Fall", env="E01", split="train")
    monkeypatch.undo()

    assert (output / ".export_journal.json").is_file()
    assert not (output / "metadata" / "sample_metadata.csv").exists()

    # Next export automatically recovers the journaled commit and proceeds cleanly.
    summary = _export(second, output, class_name="Nonfall", env="E01", split="train")
    assert not (output / ".export_journal.json").exists()
    assert summary.output_paths[0].name == "session_2__freq64.h5"
    rows = _read_metadata(output)
    assert [row["id"] for row in rows] == ["session_1__freq64", "session_2__freq64"]
    assert json.loads((output / "splits" / "train_id.json").read_text()) == [
        "session_1__freq64",
        "session_2__freq64",
    ]

    # Pre-existing unindexed orphan .h5 on disk without journal is detected explicitly.
    orphan = output / "act_Fall" / "env_E01" / "device_ESP32" / "session_99__freq64.h5"
    with h5py.File(orphan, "w") as f:
        f.create_dataset("CSI_amps", data=np.zeros((64, 500, 1), dtype=np.float32))

    third = tmp_path / "third.h5"
    _write_recording(third, duration_s=5, start_wall_clock_time="rec-3")
    with pytest.raises(ValueError, match="session_99__freq64"):
        _export(third, output, class_name="Fall", env="E01", split="train")


def test_person_split_enforcement_session_json_and_old_manifest_compat(tmp_path):
    rec1 = tmp_path / "trial_a.h5"
    rec2 = tmp_path / "trial_b.h5"
    rec3 = tmp_path / "trial_c.h5"
    _write_recording(rec1, duration_s=5, start_wall_clock_time="t1")
    _write_recording(rec2, duration_s=5, start_wall_clock_time="t2")
    _write_recording(rec3, duration_s=5, start_wall_clock_time="t3")
    # Sidecar session.json supplies person code for rec1.
    rec1.with_suffix(".session.json").write_text(
        json.dumps({"person_code": "P01", "env": "E01"}),
        encoding="utf-8",
    )

    output = tmp_path / "person-splits"
    export_main(
        [
            str(rec1),
            "--out",
            str(output),
            "--class",
            "Fall",
            "--env",
            "E01",
            "--split",
            "train",
        ]
    )

    manifest = json.loads((output / "act_Fall" / "env_E01" / "manifest.json").read_text())
    assert manifest["session_1__freq64.h5"]["person"] == "P01"

    # Same person cannot enter a different split.
    with pytest.raises(ValueError, match="Person 'P01' already appears in split 'train'"):
        _export(
            rec2,
            output,
            class_name="Nonfall",
            env="E01",
            split="val",
            person="P01",
        )

    # Same person CAN add more recordings to the same split.
    s2 = _export(
        rec2,
        output,
        class_name="Nonfall",
        env="E01",
        split="train",
        person="P01",
    )
    assert s2.output_paths[0].name == "session_2__freq64.h5"

    # Conflicting --person vs REC.session.json is rejected.
    with pytest.raises(ValueError, match="Conflicting person codes"):
        _export(
            rec1,
            output,
            class_name="Fall",
            env="E01",
            split="train",
            person="P99",
        )

    # Name-like person value with spaces is rejected.
    with pytest.raises(ValueError, match="never a name"):
        _export(
            rec3,
            output,
            class_name="Fall",
            env="E01",
            split="val",
            person="Jane Doe",
        )

    # Legacy manifest entry lacking "person" remains readable.
    legacy_manifest_path = output / "act_Fall" / "env_E01" / "manifest.json"
    legacy_data = json.loads(legacy_manifest_path.read_text())
    legacy_data["session_1__freq64.h5"].pop("person", None)
    legacy_manifest_path.write_text(json.dumps(legacy_data, indent=2), encoding="utf-8")

    s3 = _export(
        rec3,
        output,
        class_name="Fall",
        env="E01",
        split="val",
        person="P02",
    )
    assert s3.output_paths[0].name == "session_3__freq64.h5"
