"""Export recorded ESP32 CSI into the CSI-Bench 64-channel HDF5 layout."""

import argparse
import json
import logging
import math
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
class _Clip:
    output_path: Path
    manifest_path: Path
    amplitudes: np.ndarray
    interpolated_fraction: float
    manifest_entry: dict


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


def _read_recording(path: Path):
    with h5py.File(path, "r") as recording:
        if "CSI_amps" not in recording:
            raise KeyError(f"{path} does not contain a root-level CSI_amps dataset")
        amplitudes = recording["CSI_amps"][...]
        timestamp_name = "local_timestamp" if "local_timestamp" in recording else "timestamps"
        if timestamp_name not in recording:
            raise KeyError(
                f"{path} does not contain local_timestamp or timestamps"
            )
        timestamps_us = recording[timestamp_name][...]
        rssi = recording["rssi"][...] if "rssi" in recording else None
        attributes = {
            name: _json_value(recording.attrs[name])
            if name in recording.attrs
            else None
            for name in ("label", "effective_pps", "total_missing_ids")
        }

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
    return amplitudes, timestamps_us, rssi, attributes


def _restore_null_channels(amplitudes: np.ndarray) -> np.ndarray:
    restored = np.zeros((64, amplitudes.shape[1]), dtype=np.float32)
    restored[_ACTIVE_CHANNEL_INDICES] = amplitudes
    return restored


def _interpolated_frames(grid_us: np.ndarray, timestamps_us: np.ndarray) -> np.ndarray:
    positions = np.searchsorted(timestamps_us, grid_us)
    exact = np.zeros(grid_us.size, dtype=bool)
    in_range = positions < timestamps_us.size
    exact[in_range] = np.isclose(
        timestamps_us[positions[in_range]], grid_us[in_range], rtol=0, atol=1e-6
    )
    previous = positions > 0
    exact[previous] |= np.isclose(
        timestamps_us[positions[previous] - 1],
        grid_us[previous],
        rtol=0,
        atol=1e-6,
    )
    return ~exact


def _invalid_gap_frames(
    grid_us: np.ndarray, timestamps_us: np.ndarray, max_gap_us: float
) -> np.ndarray:
    invalid = np.zeros(grid_us.size, dtype=bool)
    gap_indices = np.flatnonzero(np.diff(timestamps_us) > max_gap_us)
    for index in gap_indices:
        invalid |= (grid_us > timestamps_us[index]) & (
            grid_us < timestamps_us[index + 1]
        )
    return invalid


def _matching_class(
    start_s: float, end_s: float, events: Sequence[EventInterval] | None
) -> str | None:
    if events is None:
        return None
    tolerance = 1e-9
    for event in events:
        if (
            start_s + tolerance >= event.start_s
            and end_s <= event.end_s + tolerance
        ):
            return event.class_name
    return None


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


def _save_manifest(path: Path, manifest: dict) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as manifest_file:
        json.dump(manifest, manifest_file, indent=2, allow_nan=False)
        manifest_file.write("\n")


def export_recordings(
    recording_paths: Sequence[Path | str],
    output_dir: Path | str,
    *,
    class_name: str,
    env: str,
    rate: float = 100,
    clip_frames: int = 500,
    max_gap_ms: float = 50,
    start_id: int = 1,
    events: Sequence[EventInterval] | None = None,
    notes: str = "",
) -> ExportSummary:
    """Export complete, valid clips from one or more recorded HDF5 files."""
    if class_name not in _VALID_CLASSES:
        raise ValueError("class_name must be 'Fall' or 'Nonfall'")
    if not env or env in {".", ".."} or "/" in env or "\\" in env:
        raise ValueError("env must be a non-empty path component")
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("rate must be finite and positive")
    if clip_frames < 1:
        raise ValueError("clip_frames must be positive")
    if not math.isfinite(max_gap_ms) or max_gap_ms <= 0:
        raise ValueError("max_gap_ms must be finite and positive")
    if start_id < 0:
        raise ValueError("start_id must be nonnegative")
    if not recording_paths:
        raise ValueError("at least one recording path is required")
    if events is not None and len(recording_paths) != 1:
        raise ValueError("--events can only be used with one recording")

    output_root = Path(output_dir).resolve()
    sample_period_us = 1_000_000.0 / rate
    max_gap_us = max_gap_ms * 1_000.0
    next_id = start_id
    all_output_paths: list[Path] = []
    all_fractions: list[float] = []
    total_accepted = 0
    total_rejected = 0

    for recording_path in recording_paths:
        source_path = Path(recording_path).resolve()
        amplitudes, timestamps_us, rssi, source_attrs = _read_recording(source_path)
        restored = _restore_null_channels(amplitudes)
        uniform, grid_us = resample_csi_amplitudes(
            restored, timestamps_us, sample_period_us=sample_period_us
        )
        invalid = _invalid_gap_frames(grid_us, timestamps_us, max_gap_us)
        interpolated = _interpolated_frames(grid_us, timestamps_us)
        complete_clip_count = grid_us.size // clip_frames
        source_start_us = float(timestamps_us[0])
        clips: list[_Clip] = []
        rejected = 0

        for clip_index in range(complete_clip_count):
            first = clip_index * clip_frames
            last = first + clip_frames
            if np.any(invalid[first:last]):
                rejected += 1
                continue

            start_offset_s = (float(grid_us[first]) - source_start_us) / 1_000_000
            end_offset_s = start_offset_s + clip_frames / rate
            event_class = _matching_class(start_offset_s, end_offset_s, events)
            if events is not None and event_class is None:
                rejected += 1
                continue
            clip_class = class_name if event_class is None else event_class

            env_dir = output_root / f"act_{clip_class}" / f"env_{env}"
            device_dir = env_dir / "device_ESP32"
            manifest_path = env_dir / "manifest.json"
            filename = f"session_{next_id}__freq64.h5"
            output_path = device_dir / filename
            existing_manifest = _load_manifest(manifest_path)
            if output_path.exists() or filename in existing_manifest:
                raise FileExistsError(
                    f"Refusing to overwrite existing output: {output_path}"
                )

            clip_rssi = None
            if rssi is not None:
                clip_mask = (timestamps_us >= grid_us[first]) & (
                    timestamps_us < grid_us[first] + clip_frames * sample_period_us
                )
                if np.any(clip_mask):
                    clip_rssi = float(np.mean(rssi[clip_mask]))

            fraction = float(np.mean(interpolated[first:last]))
            manifest_entry = {
                "source_recording": str(source_path),
                "start_offset_s": start_offset_s,
                "interpolated_frame_fraction": fraction,
                "mean_rssi": clip_rssi,
                "source_attrs": source_attrs,
                "notes": notes,
            }
            clips.append(
                _Clip(
                    output_path=output_path,
                    manifest_path=manifest_path,
                    amplitudes=uniform[:, first:last, np.newaxis],
                    interpolated_fraction=fraction,
                    manifest_entry=manifest_entry,
                )
            )
            next_id += 1

        manifests: dict[Path, dict] = {}
        for clip in clips:
            clip.output_path.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(clip.output_path, "x") as output_file:
                output_file.create_dataset(
                    "CSI_amps",
                    data=np.asarray(clip.amplitudes, dtype=np.float32),
                    dtype=np.float32,
                )
            manifest = manifests.setdefault(
                clip.manifest_path, _load_manifest(clip.manifest_path)
            )
            manifest[clip.output_path.name] = clip.manifest_entry
            all_output_paths.append(clip.output_path)
            all_fractions.append(clip.interpolated_fraction)
            if clip.interpolated_fraction > 0.15:
                logger.warning(
                    "%s has %.1f%% interpolated frames (limit: 15%%)",
                    clip.output_path.name,
                    clip.interpolated_fraction * 100,
                )
            total_accepted += 1

        for manifest_path, manifest in manifests.items():
            _save_manifest(manifest_path, manifest)
        total_rejected += rejected

    return ExportSummary(
        output_paths=tuple(all_output_paths),
        interpolated_fractions=tuple(all_fractions),
        accepted_clips=total_accepted,
        rejected_clips=total_rejected,
    )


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
        event_class = event.get("class")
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
        if not isinstance(event_class, str) or event_class not in _VALID_CLASSES:
            raise ValueError(f"Event {index} class must be 'Fall' or 'Nonfall'")
        events.append(EventInterval(float(start_s), float(end_s), event_class))

    events.sort(key=lambda event: event.start_s)
    if any(
        current.start_s < previous.end_s
        for previous, current in zip(events, events[1:])
    ):
        raise ValueError("Event intervals must not overlap")
    return events


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export ESP32 CSI recordings as 64-channel CSI-Bench HDF5 clips."
    )
    parser.add_argument("recordings", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="Output dataset root")
    parser.add_argument(
        "--class", dest="class_name", choices=sorted(_VALID_CLASSES), required=True
    )
    parser.add_argument("--env", required=True, help="Environment name")
    parser.add_argument("--rate", type=float, default=100, help="Output rate in Hz")
    parser.add_argument("--clip-frames", type=int, default=500)
    parser.add_argument("--max-gap-ms", type=float, default=50)
    parser.add_argument("--start-id", type=int, default=1)
    parser.add_argument(
        "--events", type=Path, help="JSON event intervals for one recording"
    )
    parser.add_argument("--notes", default="", help="Free-text recording notes")
    args = parser.parse_args(argv)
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
            class_name=args.class_name,
            env=args.env,
            rate=args.rate,
            clip_frames=args.clip_frames,
            max_gap_ms=args.max_gap_ms,
            start_id=args.start_id,
            events=events,
            notes=args.notes,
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
