"""Incrementally record ESP32 CSI amplitudes to the project HDF5 format."""

import argparse
import logging
import math
import queue
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

import h5py
import numpy as np

from esp32_stream.parser import (
    PARSER_VERSION,
    is_supported_format,
    subcarrier_mask,
)
from esp32_stream.reader import CSIReader, CSIReplay, ReaderStatsSnapshot

logger = logging.getLogger(__name__)
_TIMESTAMP_MODULUS = 1 << 32


class CSIStream(Protocol):
    @property
    def stats(self) -> ReaderStatsSnapshot: ...

    @property
    def thread(self) -> "ThreadStatus": ...

    def start(self) -> object: ...

    def stop(self) -> None: ...

    def get(self, timeout: float | None = None) -> dict: ...


class ThreadStatus(Protocol):
    def is_alive(self) -> bool: ...


@dataclass(frozen=True)
class RecordingResult:
    packets_valid: int
    packets_skipped_unsupported: int
    interrupted: bool


class _RelativeTimestamp:
    def __init__(self) -> None:
        self._origin: int | None = None
        self._previous: int | None = None
        self._wraps = 0

    def convert(self, timestamp: int) -> int:
        if (
            self._previous is not None
            and timestamp < self._previous
            and self._previous > 3 * (_TIMESTAMP_MODULUS // 4)
            and timestamp < _TIMESTAMP_MODULUS // 4
        ):
            self._wraps += 1

        unwrapped = timestamp + self._wraps * _TIMESTAMP_MODULUS
        if self._origin is None:
            self._origin = unwrapped
        self._previous = timestamp
        return unwrapped - self._origin


def _create_datasets(recording: h5py.File) -> dict[str, h5py.Dataset]:
    datasets = {
        "CSI_amps": recording.create_dataset(
            "CSI_amps",
            shape=(0, 0),
            maxshape=(None, None),
            chunks=(1, 256),
            dtype=np.float32,
        )
    }
    for name in ("timestamps", "rssi", "channel", "sequence_id", "noise_floor"):
        datasets[name] = recording.create_dataset(
            name,
            shape=(0,),
            maxshape=(None,),
            chunks=(256,),
            dtype=np.int64,
        )
    return datasets


def _append_packet(
    datasets: dict[str, h5py.Dataset],
    packet: dict,
    segment: str,
    timestamps: _RelativeTimestamp,
    channel_count: int | None,
) -> int | None:
    if not is_supported_format(packet):
        return None

    segment_values = packet.get(segment)
    mask = subcarrier_mask(packet, segment)
    if segment_values is None or mask is None:
        return None

    segment_values = np.asarray(segment_values)
    if segment_values.ndim != 1 or segment_values.shape != mask.shape:
        return None

    amplitudes = np.abs(segment_values[mask]).astype(np.float32)
    if channel_count is not None and amplitudes.size != channel_count:
        return None

    timestamp = timestamps.convert(int(packet["local_timestamp"]))
    index = datasets["timestamps"].shape[0]
    datasets["CSI_amps"].resize((amplitudes.size, index + 1))
    datasets["CSI_amps"][:, index] = amplitudes

    datasets["timestamps"].resize((index + 1,))
    datasets["timestamps"][index] = timestamp
    datasets["rssi"].resize((index + 1,))
    datasets["rssi"][index] = packet["rssi"]
    datasets["channel"].resize((index + 1,))
    datasets["channel"][index] = packet["channel"]
    datasets["sequence_id"].resize((index + 1,))
    datasets["sequence_id"][index] = packet["id"]
    datasets["noise_floor"].resize((index + 1,))
    datasets["noise_floor"][index] = packet["noise_floor"]
    return amplitudes.size


def _set_final_attributes(
    recording: h5py.File,
    datasets: dict[str, h5py.Dataset],
    stream_stats: ReaderStatsSnapshot,
    packets_valid: int,
    skipped_local: int,
    interrupted: bool,
) -> int:
    timestamps = datasets["timestamps"][...]
    intervals = np.diff(timestamps)
    if intervals.size:
        median_interval = float(np.median(intervals))
        max_interval = int(np.max(intervals))
        duration = int(timestamps[-1]) - int(timestamps[0])
        effective_pps = (
            (timestamps.size - 1) * 1_000_000 / duration if duration > 0 else 0.0
        )
    else:
        median_interval = 0.0
        max_interval = 0
        effective_pps = 0.0

    packets_skipped = skipped_local + stream_stats.unsupported_formats
    recording.attrs["packets_valid"] = packets_valid
    recording.attrs["packets_skipped_unsupported"] = packets_skipped
    recording.attrs["id_gaps"] = stream_stats.id_gap_events
    recording.attrs["total_missing_ids"] = stream_stats.id_gaps
    recording.attrs["median_interval_us"] = median_interval
    recording.attrs["max_interval_us"] = max_interval
    recording.attrs["effective_pps"] = effective_pps
    recording.attrs["parser_version"] = PARSER_VERSION
    recording.attrs["packets_seen_valid"] = stream_stats.valid_csi
    recording.attrs["id_gap_events"] = stream_stats.id_gap_events
    recording.attrs["longest_id_gap"] = stream_stats.longest_id_gap
    recording.attrs["queue_drops"] = stream_stats.queue_drops
    recording.attrs["malformed_lines"] = stream_stats.malformed
    recording.attrs["non_csi_lines"] = stream_stats.non_csi
    recording.attrs["interrupted"] = interrupted
    recording.flush()
    return packets_skipped


def record_stream(
    stream: CSIStream,
    output_path: Path | str,
    segment: str = "lltf",
    source: str = "live",
    label: str | None = None,
    seconds: float | None = None,
) -> RecordingResult:
    """Record selected segment amplitudes and packet metadata incrementally."""
    if segment not in {"lltf", "htltf"}:
        raise ValueError("segment must be 'lltf' or 'htltf'")
    if source not in {"live", "replay"}:
        raise ValueError("source must be 'live' or 'replay'")
    if seconds is not None and (seconds <= 0 or not math.isfinite(seconds)):
        raise ValueError("seconds must be finite and positive")

    output_path = Path(output_path)
    start_wall_clock = datetime.now(timezone.utc).isoformat()
    started_at = time.monotonic()
    deadline = started_at + seconds if seconds is not None else None
    timestamp_clock = _RelativeTimestamp()
    packets_valid = 0
    skipped_local = 0
    channel_count: int | None = None
    interrupted = False

    with h5py.File(output_path, "w") as recording:
        datasets = _create_datasets(recording)
        recording.attrs["segment"] = segment
        recording.attrs["source"] = source
        recording.attrs["start_wall_clock_time"] = start_wall_clock
        recording.attrs["label"] = "" if label is None else label
        recording.attrs["parser_version"] = PARSER_VERSION
        recording.attrs["timestamps_unit"] = "microseconds relative to first recorded packet"

        last_flush = time.monotonic()
        try:
            stream.start()
            while True:
                now = time.monotonic()
                if deadline is not None and now >= deadline:
                    break
                timeout = 0.1 if deadline is None else min(0.1, deadline - now)
                try:
                    packet = stream.get(timeout=timeout)
                except queue.Empty:
                    if not stream.thread.is_alive():
                        break
                    continue

                resulting_channels = _append_packet(
                    datasets,
                    packet,
                    segment,
                    timestamp_clock,
                    channel_count,
                )
                if resulting_channels is None:
                    skipped_local += 1
                    continue

                channel_count = resulting_channels
                packets_valid += 1
                current_time = time.monotonic()
                if packets_valid % 64 == 0 or current_time - last_flush >= 1.0:
                    recording.flush()
                    last_flush = current_time
        except KeyboardInterrupt:
            interrupted = True
            logger.info("Recording interrupted; finalizing the HDF5 file")
        finally:
            try:
                stream.stop()
            finally:
                _set_final_attributes(
                    recording,
                    datasets,
                    stream.stats,
                    packets_valid,
                    skipped_local,
                    interrupted,
                )

    return RecordingResult(
        packets_valid=packets_valid,
        packets_skipped_unsupported=skipped_local + stream.stats.unsupported_formats,
        interrupted=interrupted,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record one ESP32 CSI segment to the CSI_amps HDF5 format."
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--port", help="Serial port, e.g. COM5")
    source_group.add_argument("--replay", type=Path, help="Replay a saved raw CSI log")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--seconds", type=float, help="Stop after this many seconds")
    parser.add_argument("--out", type=Path, required=True, help="Output .h5 path")
    parser.add_argument(
        "--segment",
        choices=("lltf", "htltf"),
        default="lltf",
        help="CSI segment to record (default: lltf)",
    )
    parser.add_argument("--label", help="Optional free-text recording label")
    args = parser.parse_args(argv)
    if args.seconds is not None and (
        args.seconds <= 0 or not math.isfinite(args.seconds)
    ):
        parser.error("--seconds must be finite and positive")
    if args.baud < 1:
        parser.error("--baud must be positive")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    source = "replay" if args.replay is not None else "live"
    if args.replay is not None:
        stream = CSIReplay(args.replay, queue_size=8192)
    else:
        stream = CSIReader(args.port, baud=args.baud, queue_size=8192)

    try:
        result = record_stream(
            stream,
            args.out,
            segment=args.segment,
            source=source,
            label=args.label,
            seconds=args.seconds,
        )
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error

    print(f"Recording: {args.out.resolve()}")
    print(f"Packets recorded: {result.packets_valid}")
    print(f"Packets skipped (unsupported/missing segment): {result.packets_skipped_unsupported}")
    if result.interrupted:
        print("Recording interrupted; output file was finalized")


if __name__ == "__main__":
    main()
