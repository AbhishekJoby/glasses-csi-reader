"""Export recorded ESP32 CSI into the CSI-Bench 64-channel HDF5 layout."""

import argparse
import csv
import json
import logging
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np

from esp32_stream.parser import _NULL_SUBCARRIER_INDICES
from preprocessing.resample import resample_csi_amplitudes

logger = logging.getLogger(__name__)
_NULL_CHANNEL_INDICES = _NULL_SUBCARRIER_INDICES[("lltf", 64)]
_ACTIVE_CHANNEL_INDICES = np.setdiff1d(
    np.arange(64), np.asarray(_NULL_CHANNEL_INDICES, dtype=np.intp)
)
_VALID_CLASSES = {"Fall", "Nonfall"}
_VALID_SPLITS = {"train", "val", "test"}
_METADATA_FIELDS = ("id", "device", "file_path")
_SESSION_ID_PATTERN = re.compile(r"session_(\d+)(?:__|$)")
_PERSON_CODE_PATTERN = re.compile(r"[A-Za-z0-9_-]+")
_SESSION_PERSON_KEYS = (
    "person_code",
    "person",
    "participant_code",
    "participant_id",
    "participant",
)
_LOCK_FILENAME = ".export.lock"
_JOURNAL_FILENAME = ".export_journal.json"


@dataclass(frozen=True)
class EventInterval:
    start_s: float
    end_s: float
    class_name: str


@dataclass(frozen=True)
class ExportSummary:
    output_paths: tuple[Path, ...]
    interpolated_fractions: tuple[float, ...]
    accepted_clips: int
    rejected_clips: int


@dataclass(frozen=True)
class _Recording:
    path: Path
    amplitudes: np.ndarray
    timestamps_us: np.ndarray
    rssi: np.ndarray | None
    source_attrs: dict
    start_wall_clock_time: str | None
    person_code: str | None


@dataclass(frozen=True)
class _Clip:
    recording: _Recording
    class_name: str
    amplitudes: np.ndarray
    start_offset_s: float
    interpolated_fraction: float
    mean_rssi: float | None


@dataclass(frozen=True)
class _ExistingManifestEntry:
    source_path: Path | None
    start_wall_clock_time: str | None
    person_code: str | None
    split: str | None
    file_id: str


class _OutputRootLock:
    """Cross-platform exclusive lock file around output-root allocation and writes."""

    def __init__(self, output_root: Path, timeout_s: float = 10.0) -> None:
        self.lock_path = output_root / _LOCK_FILENAME
        self.timeout_s = timeout_s
        self._acquired = False

    def __enter__(self) -> "_OutputRootLock":
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.timeout_s
        while True:
            try:
                fd = os.open(
                    self.lock_path,
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                )
            except FileExistsError as error:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Export lock {self.lock_path} is held by another process "
                        f"(timed out after {self.timeout_s:.1f}s)"
                    ) from error
                time.sleep(0.05)
            else:
                try:
                    os.write(
                        fd,
                        json.dumps(
                            {"pid": os.getpid(), "created_at": time.time()}
                        ).encode("utf-8"),
                    )
                finally:
                    os.close(fd)
                self._acquired = True
                return self

    def __exit__(self, *_) -> None:
        if self._acquired:
            self.lock_path.unlink(missing_ok=True)
            self._acquired = False


def _validate_person_code(code: str) -> str:
    if not isinstance(code, str) or not _PERSON_CODE_PATTERN.fullmatch(code):
        raise ValueError(
            f"person code must match [A-Za-z0-9_-]+ (like P01, never a name), got {code!r}"
        )
    return code


def _resolve_person_code(recording_path: Path, cli_person: str | None) -> str | None:
    validated_cli = _validate_person_code(cli_person) if cli_person is not None else None
    session_path = recording_path.with_suffix(".session.json")
    session_person: str | None = None
    if session_path.is_file():
        try:
            with session_path.open("r", encoding="utf-8") as session_file:
                session_data = json.load(session_file)
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(
                f"Cannot read session metadata {session_path}: {error}"
            ) from error
        if not isinstance(session_data, dict):
            raise ValueError(f"Session metadata must be a JSON object: {session_path}")
        for key in _SESSION_PERSON_KEYS:
            value = session_data.get(key)
            if isinstance(value, str) and value.strip():
                session_person = _validate_person_code(value.strip())
                break

    if (
        validated_cli is not None
        and session_person is not None
        and validated_cli != session_person
    ):
        raise ValueError(
            f"Conflicting person codes for {recording_path}: "
            f"--person={validated_cli!r} vs {session_path.name}={session_person!r}"
        )
    return validated_cli if validated_cli is not None else session_person


def _json_value(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray):
        return [_json_value(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported HDF5 attribute value: {type(value).__name__}")


def _read_recording(path: Path, *, cli_person: str | None = None) -> _Recording:
    person_code = _resolve_person_code(path, cli_person)
    with h5py.File(path, "r") as recording:
        if "CSI_amps" not in recording:
            raise KeyError(f"{path} does not contain a root-level CSI_amps dataset")
        amplitudes = recording["CSI_amps"][...]
        timestamp_name = (
            "local_timestamp" if "local_timestamp" in recording else "timestamps"
        )
        if timestamp_name not in recording:
            raise KeyError(f"{path} does not contain local_timestamp or timestamps")
        timestamps_us = recording[timestamp_name][...]
        rssi = recording["rssi"][...] if "rssi" in recording else None
        source_attrs = {
            name: _json_value(recording.attrs[name])
            if name in recording.attrs
            else None
            for name in ("label", "effective_pps", "total_missing_ids")
        }
        start_wall_clock_time = (
            _json_value(recording.attrs["start_wall_clock_time"])
            if "start_wall_clock_time" in recording.attrs
            else None
        )

    if amplitudes.ndim != 2 or amplitudes.shape[0] != len(_ACTIVE_CHANNEL_INDICES):
        raise ValueError(
            f"{path} CSI_amps must have shape (52, time), got {amplitudes.shape}"
        )
    if amplitudes.shape[1] < 2:
        raise ValueError(f"{path} must contain at least two CSI samples")
    if np.any(amplitudes < 0):
        raise ValueError(f"{path} CSI_amps contains negative values")
    if rssi is not None and (rssi.ndim != 1 or rssi.size != amplitudes.shape[1]):
        raise ValueError(f"{path} rssi must be one-dimensional and match CSI_amps")
    if start_wall_clock_time is not None and not isinstance(
        start_wall_clock_time, str
    ):
        start_wall_clock_time = str(start_wall_clock_time)
    return _Recording(
        path=path,
        amplitudes=amplitudes,
        timestamps_us=timestamps_us,
        rssi=rssi,
        source_attrs=source_attrs,
        start_wall_clock_time=start_wall_clock_time,
        person_code=person_code,
    )


def _restore_null_channels(amplitudes: np.ndarray) -> np.ndarray:
    restored = np.zeros((64, amplitudes.shape[1]), dtype=np.float32)
    restored[_ACTIVE_CHANNEL_INDICES] = amplitudes
    return restored


def _invalid_gap_frames(
    grid_us: np.ndarray, timestamps_us: np.ndarray, max_gap_us: float
) -> np.ndarray:
    invalid = np.zeros(grid_us.size, dtype=bool)
    for index in np.flatnonzero(np.diff(timestamps_us) > max_gap_us):
        invalid |= (grid_us > timestamps_us[index]) & (
            grid_us < timestamps_us[index + 1]
        )
    return invalid


def _make_clip(
    recording: _Recording,
    uniform: np.ndarray,
    grid_us: np.ndarray,
    first: int,
    clip_frames: int,
    rate: float,
    class_name: str,
) -> _Clip:
    clip_start_us = float(grid_us[first])
    clip_end_us = clip_start_us + clip_frames * (1_000_000.0 / rate)
    first_packet = int(np.searchsorted(recording.timestamps_us, clip_start_us, side="left"))
    last_packet = int(np.searchsorted(recording.timestamps_us, clip_end_us, side="left"))
    real_packets = last_packet - first_packet
    fraction = max(0.0, 1.0 - real_packets / clip_frames)
    mean_rssi = None
    if recording.rssi is not None and real_packets:
        mean_rssi = float(np.mean(recording.rssi[first_packet:last_packet]))
    return _Clip(
        recording=recording,
        class_name=class_name,
        amplitudes=uniform[:, first : first + clip_frames, np.newaxis],
        start_offset_s=(clip_start_us - float(recording.timestamps_us[0])) / 1_000_000,
        interpolated_fraction=fraction,
        mean_rssi=mean_rssi,
    )


def _plan_without_events(
    recording: _Recording,
    uniform: np.ndarray,
    grid_us: np.ndarray,
    invalid: np.ndarray,
    *,
    class_name: str,
    rate: float,
    clip_frames: int,
) -> tuple[list[_Clip], int]:
    clips = []
    rejected = 0
    cursor = 0
    while cursor + clip_frames <= grid_us.size:
        bad_frames = np.flatnonzero(invalid[cursor : cursor + clip_frames])
        if bad_frames.size == 0:
            clips.append(
                _make_clip(
                    recording, uniform, grid_us, cursor, clip_frames, rate, class_name
                )
            )
            cursor += clip_frames
            continue

        rejected += 1
        first_invalid = cursor + int(bad_frames[0])
        next_valid = np.flatnonzero(~invalid[first_invalid + 1 :])
        if next_valid.size == 0:
            break
        cursor = first_invalid + 1 + int(next_valid[0])
    return clips, rejected


def _plan_with_events(
    recording: _Recording,
    uniform: np.ndarray,
    grid_us: np.ndarray,
    invalid: np.ndarray,
    events: Sequence[EventInterval],
    *,
    rate: float,
    clip_frames: int,
) -> tuple[list[_Clip], int]:
    clips = []
    rejected = 0
    source_start_us = float(recording.timestamps_us[0])
    clip_duration_us = clip_frames * (1_000_000.0 / rate)
    for event in events:
        event_start_us = source_start_us + event.start_s * 1_000_000.0
        event_end_us = source_start_us + event.end_s * 1_000_000.0
        cursor = int(np.searchsorted(grid_us, event_start_us, side="left"))
        interval_clips = []
        had_gap = False
        had_incomplete_recording_clip = False

        while cursor < grid_us.size:
            if grid_us[cursor] + clip_duration_us > event_end_us + 1e-6:
                break
            if cursor + clip_frames > grid_us.size:
                had_incomplete_recording_clip = True
                rejected += 1
                break
            if np.any(invalid[cursor : cursor + clip_frames]):
                had_gap = True
                rejected += 1
            else:
                interval_clips.append(
                    _make_clip(
                        recording,
                        uniform,
                        grid_us,
                        cursor,
                        clip_frames,
                        rate,
                        event.class_name,
                    )
                )
            cursor += clip_frames

        clips.extend(interval_clips)
        if not interval_clips:
            if had_gap:
                reason = "gap intersects the candidate clip"
            elif had_incomplete_recording_clip:
                reason = "recording ends before the clip is complete"
            else:
                reason = "interval is too short for a complete clip"
            logger.warning(
                "Event interval %.3f-%.3f s yielded no clip: %s",
                event.start_s,
                event.end_s,
                reason,
            )
    return clips, rejected


def _load_events(path: Path) -> list[EventInterval]:
    try:
        with path.open("r", encoding="utf-8") as events_file:
            raw_events = json.load(events_file)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read events file {path}: {error}") from error
    if not isinstance(raw_events, list):
        raise ValueError("events JSON must be a list of intervals")

    events = []
    for index, event in enumerate(raw_events):
        if not isinstance(event, dict):
            raise ValueError(f"Event {index} must be a JSON object")
        start_s = event.get("start_s")
        end_s = event.get("end_s")
        class_name = event.get("class")
        if (
            isinstance(start_s, bool)
            or not isinstance(start_s, (int, float))
            or not math.isfinite(start_s)
            or isinstance(end_s, bool)
            or not isinstance(end_s, (int, float))
            or not math.isfinite(end_s)
            or start_s < 0
            or end_s <= start_s
        ):
            raise ValueError(
                f"Event {index} must have finite start_s >= 0 and end_s > start_s"
            )
        if not isinstance(class_name, str) or class_name not in _VALID_CLASSES:
            raise ValueError(f"Event {index} class must be 'Fall' or 'Nonfall'")
        events.append(EventInterval(float(start_s), float(end_s), class_name))

    events.sort(key=lambda event: event.start_s)
    if any(
        current.start_s < previous.end_s
        for previous, current in zip(events, events[1:])
    ):
        raise ValueError("Event intervals must not overlap")
    return events


def _load_manifest(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as manifest_file:
            manifest = json.load(manifest_file)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read manifest {path}: {error}") from error
    if not isinstance(manifest, dict):
        raise ValueError(f"Manifest must contain a JSON object: {path}")
    return manifest


def _load_split_ids(output_root: Path) -> dict[str, list[str]]:
    split_ids = {}
    for split in sorted(_VALID_SPLITS):
        path = output_root / "splits" / f"{split}_id.json"
        if not path.exists():
            split_ids[split] = []
            continue
        try:
            with path.open("r", encoding="utf-8") as split_file:
                ids = json.load(split_file)
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Cannot read split index {path}: {error}") from error
        if not isinstance(ids, list) or any(not isinstance(item, str) for item in ids):
            raise ValueError(f"Split index must contain a JSON list of strings: {path}")
        if len(set(ids)) != len(ids):
            raise ValueError(f"Split index contains duplicate IDs: {path}")
        split_ids[split] = ids
    return split_ids


def _load_metadata(output_root: Path) -> tuple[list[str], list[dict]]:
    path = output_root / "metadata" / "sample_metadata.csv"
    if not path.exists():
        return list(_METADATA_FIELDS), []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as metadata_file:
            reader = csv.DictReader(metadata_file)
            fields = reader.fieldnames
            rows = list(reader)
    except OSError as error:
        raise ValueError(f"Cannot read metadata index {path}: {error}") from error
    if fields is None or not set(_METADATA_FIELDS).issubset(fields):
        raise ValueError(
            f"Metadata index must have columns {', '.join(_METADATA_FIELDS)}: {path}"
        )
    ids = [row["id"] for row in rows]
    if any(not item for item in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"Metadata index contains empty or duplicate IDs: {path}")
    return fields, rows


def _session_number(file_id: str) -> int | None:
    match = _SESSION_ID_PATTERN.match(file_id)
    return int(match.group(1)) if match else None


def _load_existing_manifests(
    output_root: Path, split_ids: dict[str, list[str]]
) -> tuple[list[_ExistingManifestEntry], set[int]]:
    id_to_split = {}
    for split, ids in split_ids.items():
        for file_id in ids:
            if file_id in id_to_split and id_to_split[file_id] != split:
                raise ValueError(f"ID {file_id!r} appears in multiple split indexes")
            id_to_split[file_id] = split

    entries = []
    used_numbers = set()
    if not output_root.exists():
        return entries, used_numbers
    for manifest_path in output_root.rglob("manifest.json"):
        manifest = _load_manifest(manifest_path)
        for filename, value in manifest.items():
            if not isinstance(value, dict):
                raise ValueError(
                    f"Manifest entry must be a JSON object: {manifest_path}:{filename}"
                )
            file_id = Path(filename).stem
            number = _session_number(file_id)
            if number is not None:
                used_numbers.add(number)
            source_value = value.get("source_recording")
            source_path = (
                Path(source_value).resolve()
                if isinstance(source_value, str) and source_value
                else None
            )
            wall_clock = value.get("source_start_wall_clock_time")
            if wall_clock is not None and not isinstance(wall_clock, str):
                wall_clock = str(wall_clock)
            split = value.get("split")
            if split is None:
                split = id_to_split.get(file_id)
            if split is not None and split not in _VALID_SPLITS:
                raise ValueError(
                    f"Invalid split {split!r} in {manifest_path}:{filename}"
                )
            raw_person = value.get("person")
            if not (isinstance(raw_person, str) and raw_person.strip()):
                raw_person = value.get("person_code")
            person_code = (
                raw_person.strip()
                if isinstance(raw_person, str) and raw_person.strip()
                else None
            )
            entries.append(
                _ExistingManifestEntry(
                    source_path=source_path,
                    start_wall_clock_time=wall_clock,
                    person_code=person_code,
                    split=split,
                    file_id=file_id,
                )
            )
    return entries, used_numbers


def _check_source_split(
    recording: _Recording,
    existing_entries: Sequence[_ExistingManifestEntry],
    split: str,
) -> None:
    for entry in existing_entries:
        same_path = entry.source_path == recording.path
        same_start = (
            recording.start_wall_clock_time is not None
            and entry.start_wall_clock_time is not None
            and recording.start_wall_clock_time == entry.start_wall_clock_time
        )
        same_person = (
            recording.person_code is not None
            and entry.person_code is not None
            and recording.person_code == entry.person_code
        )
        if not (same_path or same_start or same_person):
            continue
        label = (
            f"Person {recording.person_code!r}"
            if same_person and not (same_path or same_start)
            else str(recording.path)
        )
        if entry.split is None:
            raise ValueError(
                f"{label} already appears in the output but its split "
                "cannot be determined from the manifest/index"
            )
        if entry.split != split:
            raise ValueError(
                f"{label} already appears in split {entry.split!r}; "
                f"refusing to add it to {split!r}"
            )


def _used_session_numbers(
    output_root: Path,
    used_numbers: set[int],
    metadata_rows: Sequence[dict],
    split_ids: dict[str, list[str]],
) -> set[int]:
    used = set(used_numbers)
    for row in metadata_rows:
        number = _session_number(row["id"])
        if number is not None:
            used.add(number)
    for ids in split_ids.values():
        for file_id in ids:
            number = _session_number(file_id)
            if number is not None:
                used.add(number)
    if output_root.exists():
        for path in output_root.rglob("*.h5"):
            number = _session_number(path.stem)
            if number is not None:
                used.add(number)
    return used


def _temp_path(target: Path) -> Path:
    return target.with_name(f".{target.name}.{os.getpid()}.tmp")


def _save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_path(path)
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as output_file:
            json.dump(value, output_file, indent=2, allow_nan=False)
            output_file.write("\n")
            output_file.flush()
            os.fsync(output_file.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_json_file(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output_file:
        json.dump(value, output_file, indent=2, allow_nan=False)
        output_file.write("\n")
        output_file.flush()
        os.fsync(output_file.fileno())


def _write_csv_file(
    path: Path, fields: Sequence[str], rows: Sequence[dict]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        metadata_file.flush()
        os.fsync(metadata_file.fileno())


def _cleanup_temp_files(output_root: Path) -> None:
    if not output_root.exists():
        return
    for temp_file in output_root.rglob("*.tmp"):
        if temp_file.is_file():
            temp_file.unlink(missing_ok=True)


def _recover_partial_export(output_root: Path) -> None:
    if not output_root.exists():
        return
    journal_path = output_root / _JOURNAL_FILENAME
    if journal_path.is_file():
        try:
            journal = _load_manifest(journal_path)
            raw_moves = journal.get("moves", [])
            moves = [(Path(src), Path(dst)) for src, dst in raw_moves]
        except (OSError, TypeError, ValueError) as error:
            raise ValueError(
                f"Corrupt export journal {journal_path}; inspect output root: {error}"
            ) from error

        if moves and all(src.is_file() or dst.is_file() for src, dst in moves):
            logger.warning(
                "Recovering interrupted export from %s (%d files)",
                journal_path,
                len(moves),
            )
            for src, dst in moves:
                if src.is_file():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(src, dst)
        else:
            logger.warning(
                "Rolling back incomplete export journal %s",
                journal_path,
            )
            for src, dst in moves:
                src.unlink(missing_ok=True)
                if dst.suffix == ".h5" and dst.is_file():
                    dst.unlink(missing_ok=True)
        journal_path.unlink(missing_ok=True)

    _cleanup_temp_files(output_root)

    split_ids = _load_split_ids(output_root)
    _, metadata_rows = _load_metadata(output_root)
    metadata_id_set = {row["id"] for row in metadata_rows}
    split_id_set = {file_id for ids in split_ids.values() for file_id in ids}
    disk_h5_ids = {
        path.stem
        for path in output_root.rglob("*.h5")
        if not path.name.startswith(".")
    }
    unindexed = (disk_h5_ids - metadata_id_set) | (disk_h5_ids - split_id_set)
    if unindexed:
        raise ValueError(
            f"Partial or inconsistent earlier export detected in {output_root}: "
            f"HDF5 clip(s) missing from indexes: {sorted(unindexed)}"
        )


def export_recordings(
    recording_paths: Sequence[Path | str],
    output_dir: Path | str,
    *,
    split: str,
    class_name: str | None = None,
    env: str,
    rate: float = 100,
    clip_frames: int = 500,
    max_gap_ms: float = 100,
    start_id: int | None = None,
    events: Sequence[EventInterval] | None = None,
    notes: str = "",
    person: str | None = None,
    lock_timeout_s: float = 10.0,
) -> ExportSummary:
    """Export complete, valid clips and append the CSI-Bench dataset indexes."""
    if split not in _VALID_SPLITS:
        raise ValueError("split must be 'train', 'val', or 'test'")
    if events is None:
        if class_name not in _VALID_CLASSES:
            raise ValueError("class_name must be 'Fall' or 'Nonfall' without events")
    elif class_name is not None:
        raise ValueError("class_name must not be specified with events")
    if not re.fullmatch(r"E\d{2,}", env):
        raise ValueError("env must be E followed by at least two digits")
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("rate must be finite and positive")
    if isinstance(clip_frames, bool) or not isinstance(clip_frames, int) or clip_frames < 1:
        raise ValueError("clip_frames must be a positive integer")
    if not math.isfinite(max_gap_ms) or max_gap_ms <= 0:
        raise ValueError("max_gap_ms must be finite and positive")
    if start_id is not None and (
        isinstance(start_id, bool) or not isinstance(start_id, int) or start_id < 0
    ):
        raise ValueError("start_id must be a nonnegative integer")
    if not recording_paths:
        raise ValueError("at least one recording path is required")
    if events is not None and len(recording_paths) != 1:
        raise ValueError("--events can only be used with one recording")
    if person is not None:
        _validate_person_code(person)
    if not math.isfinite(lock_timeout_s) or lock_timeout_s < 0:
        raise ValueError("lock_timeout_s must be finite and nonnegative")

    output_root = Path(output_dir).resolve()
    sample_period_us = 1_000_000.0 / rate
    max_gap_us = max_gap_ms * 1_000.0

    with _OutputRootLock(output_root, timeout_s=lock_timeout_s):
        _recover_partial_export(output_root)
        split_ids = _load_split_ids(output_root)
        metadata_fields, metadata_rows = _load_metadata(output_root)
        existing_entries, manifest_ids = _load_existing_manifests(
            output_root, split_ids
        )
        used_ids = _used_session_numbers(
            output_root, manifest_ids, metadata_rows, split_ids
        )

        planned: list[_Clip] = []
        rejected_clips = 0
        for source in recording_paths:
            recording = _read_recording(
                Path(source).resolve(), cli_person=person
            )
            _check_source_split(recording, existing_entries, split)
            restored = _restore_null_channels(recording.amplitudes)
            uniform, grid_us = resample_csi_amplitudes(
                restored, recording.timestamps_us, sample_period_us=sample_period_us
            )
            invalid = _invalid_gap_frames(
                grid_us, recording.timestamps_us, max_gap_us
            )
            if events is None:
                clips, rejected = _plan_without_events(
                    recording,
                    uniform,
                    grid_us,
                    invalid,
                    class_name=class_name,
                    rate=rate,
                    clip_frames=clip_frames,
                )
            else:
                clips, rejected = _plan_with_events(
                    recording,
                    uniform,
                    grid_us,
                    invalid,
                    events,
                    rate=rate,
                    clip_frames=clip_frames,
                )
            planned.extend(clips)
            rejected_clips += rejected

        first_id = (
            max(used_ids, default=0) + 1 if start_id is None else start_id
        )
        output_paths = []
        interpolated_fractions = []
        manifest_updates: dict[Path, dict] = {}
        metadata_entries = []
        split_updates = {name: list(ids) for name, ids in split_ids.items()}
        for offset, clip in enumerate(planned):
            session_id = first_id + offset
            if session_id in used_ids:
                raise FileExistsError(
                    f"Session ID {session_id} already exists in the output root"
                )
            file_id = f"session_{session_id}__freq64"
            filename = f"{file_id}.h5"
            environment = output_root / f"act_{clip.class_name}" / f"env_{env}"
            output_path = environment / "device_ESP32" / filename
            manifest_path = environment / "manifest.json"
            manifest = manifest_updates.setdefault(
                manifest_path, _load_manifest(manifest_path)
            )
            if output_path.exists() or filename in manifest:
                raise FileExistsError(
                    f"Refusing to overwrite existing output: {output_path}"
                )
            manifest[filename] = {
                "source_recording": str(clip.recording.path),
                "start_wall_clock_time": clip.recording.start_wall_clock_time,
                "source_start_wall_clock_time": clip.recording.start_wall_clock_time,
                "start_offset_s": clip.start_offset_s,
                "interpolated_frame_fraction": clip.interpolated_fraction,
                "mean_rssi": clip.mean_rssi,
                "source_attrs": clip.recording.source_attrs,
                "person": clip.recording.person_code,
                "notes": notes,
                "split": split,
            }
            metadata_entries.append(
                {
                    "id": file_id,
                    "device": "ESP32",
                    "file_path": output_path.relative_to(output_root).as_posix(),
                }
            )
            split_updates[split].append(file_id)
            output_paths.append(output_path)
            interpolated_fractions.append(clip.interpolated_fraction)

        # Validate that the selected ID range and all index entries are unique before
        # creating any output files.
        allocated_ids = [entry["id"] for entry in metadata_entries]
        if len(set(allocated_ids)) != len(allocated_ids):
            raise FileExistsError("The export would allocate duplicate session IDs")
        existing_metadata_ids = {row["id"] for row in metadata_rows}
        if any(file_id in existing_metadata_ids for file_id in allocated_ids):
            raise FileExistsError("An allocated session ID already exists in metadata")

        staged_moves: list[tuple[Path, Path]] = []
        journal_path = output_root / _JOURNAL_FILENAME
        committed_journal = False
        try:
            for clip, output_path in zip(planned, output_paths):
                output_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_h5 = _temp_path(output_path)
                staged_moves.append((tmp_h5, output_path))
                with h5py.File(tmp_h5, "w") as output_file:
                    output_file.create_dataset(
                        "CSI_amps",
                        data=np.asarray(clip.amplitudes, dtype=np.float32),
                        dtype=np.float32,
                    )
                if clip.interpolated_fraction > 0.15:
                    logger.warning(
                        "%s has %.1f%% interpolated frames (limit: 15%%)",
                        output_path.name,
                        clip.interpolated_fraction * 100,
                    )

            for manifest_path, manifest in manifest_updates.items():
                tmp_manifest = _temp_path(manifest_path)
                staged_moves.append((tmp_manifest, manifest_path))
                _write_json_file(tmp_manifest, manifest)

            metadata_path = output_root / "metadata" / "sample_metadata.csv"
            tmp_metadata = _temp_path(metadata_path)
            staged_moves.append((tmp_metadata, metadata_path))
            _write_csv_file(
                tmp_metadata, metadata_fields, [*metadata_rows, *metadata_entries]
            )

            for split_name, ids in split_updates.items():
                split_path = output_root / "splits" / f"{split_name}_id.json"
                tmp_split = _temp_path(split_path)
                staged_moves.append((tmp_split, split_path))
                _write_json_file(tmp_split, ids)

            _save_json(
                journal_path,
                {"moves": [[str(src), str(dst)] for src, dst in staged_moves]},
            )
            committed_journal = True

            for src, dst in staged_moves:
                os.replace(src, dst)
            journal_path.unlink(missing_ok=True)
        except Exception:
            if not committed_journal:
                for src, _ in staged_moves:
                    src.unlink(missing_ok=True)
            raise

        for split_name in ("train", "val"):
            if not split_updates[split_name]:
                logger.warning(
                    "CSI-Bench %s split is empty; the collaborator loader may fall "
                    "back to a random split across all HDF5 files.",
                    split_name,
                )

    return ExportSummary(
        output_paths=tuple(output_paths),
        interpolated_fractions=tuple(interpolated_fractions),
        accepted_clips=len(output_paths),
        rejected_clips=rejected_clips,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export ESP32 CSI recordings as CSI-Bench HDF5 clips."
    )
    parser.add_argument("recordings", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="Output dataset root")
    parser.add_argument("--class", dest="class_name", choices=sorted(_VALID_CLASSES))
    parser.add_argument("--env", required=True, help="Environment ID, e.g. E01")
    parser.add_argument("--split", choices=sorted(_VALID_SPLITS), required=True)
    parser.add_argument("--rate", type=float, default=100, help="Output rate in Hz")
    parser.add_argument("--clip-frames", type=int, default=500)
    parser.add_argument("--max-gap-ms", type=float, default=100)
    parser.add_argument(
        "--start-id", type=int, help="First session ID; defaults to max existing ID + 1"
    )
    parser.add_argument(
        "--events", type=Path, help="JSON event intervals for one recording"
    )
    parser.add_argument("--notes", default="", help="Free-text room/recording notes")
    parser.add_argument(
        "--person",
        default=None,
        help="Participant code (e.g. P01, never a name); overrides absent session JSON",
    )
    parser.add_argument(
        "--lock-timeout",
        type=float,
        default=10.0,
        help="Seconds to wait for the output-root export lock (default: 10)",
    )
    args = parser.parse_args(argv)
    if args.events is not None and args.class_name is not None:
        parser.error("--class must not be specified with --events")
    if args.events is None and args.class_name is None:
        parser.error("--class is required when --events is not specified")
    if args.events is not None and len(args.recordings) != 1:
        parser.error("--events can only be used with one recording")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        events = _load_events(args.events) if args.events is not None else None
        summary = export_recordings(
            args.recordings,
            args.out,
            split=args.split,
            class_name=args.class_name,
            env=args.env,
            rate=args.rate,
            clip_frames=args.clip_frames,
            max_gap_ms=args.max_gap_ms,
            start_id=args.start_id,
            events=events,
            notes=args.notes,
            person=args.person,
            lock_timeout_s=args.lock_timeout,
        )
    except (FileNotFoundError, FileExistsError, KeyError, OSError, TypeError, ValueError) as error:
        raise SystemExit(str(error)) from error

    for path, fraction in zip(summary.output_paths, summary.interpolated_fractions):
        print(f"{path}: interpolated frames {fraction:.1%}")
    print(
        f"Accepted clips: {summary.accepted_clips}; "
        f"rejected clips: {summary.rejected_clips}"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    main()
