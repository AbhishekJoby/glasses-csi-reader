"""Generate a synthetic ESP32 CSI_DATA replay log for pipeline testing.

This generator produces synthetic CSI_DATA lines solely to test the
CSIReplay -> live_detect -> alerts pipeline without hardware. It does NOT
represent a real human fall or real Wi-Fi channel physics.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from esp32_stream.parser import _NULL_SUBCARRIER_INDICES

_LLTF_NULLS = set(_NULL_SUBCARRIER_INDICES[("lltf", 64)])


@dataclass(frozen=True)
class SyntheticReplaySummary:
    """Metadata describing a generated synthetic CSI_DATA replay log."""

    output_path: Path
    packets_written: int
    missing_ids: int
    duration_s: float
    disturbance_start_s: float
    disturbance_end_s: float


def _format_csi_data_line(
    packet_id: int,
    rssi: int,
    timestamp_us: int,
    iq_values: list[int],
) -> str:
    fields = [
        "CSI_DATA",
        str(packet_id),
        "1a:00:00:00:00:00",
        str(rssi),
        "11",
        "1",
        "0",
        "0",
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
        str(timestamp_us),
        "0",
        "47",
        "1",
        str(len(iq_values)),
        "0",
    ]
    return ",".join(fields) + "," + json.dumps(json.dumps(iq_values, separators=(",", ":")))


def generate_synthetic_replay(
    output_path: Path,
    *,
    quiet_before_s: float = 5.0,
    disturbance_s: float = 1.0,
    quiet_after_s: float = 6.0,
    rate_hz: float = 90.0,
    missing_id_count: int = 3,
    seed: int = 42,
) -> SyntheticReplaySummary:
    """Write a synthetic CSI_DATA log with quiet -> disturbance -> quiet segments.

    For testing the live_detect -> alerts pipeline only; does not represent a real fall.
    """
    if quiet_before_s <= 0 or disturbance_s <= 0 or quiet_after_s <= 0:
        raise ValueError("segment durations must be positive")
    if rate_hz <= 0:
        raise ValueError("rate_hz must be positive")
    if missing_id_count < 0:
        raise ValueError("missing_id_count must be non-negative")

    total_s = quiet_before_s + disturbance_s + quiet_after_s
    disturbance_start_s = quiet_before_s
    disturbance_end_s = quiet_before_s + disturbance_s
    nominal_interval_us = int(round(1_000_000.0 / rate_hz))
    total_slots = max(3, int(round(total_s * rate_hz)))

    # Place missing packet IDs away from start/end boundaries so sequence gaps appear clearly.
    if missing_id_count > 0 and total_slots > missing_id_count + 4:
        drop_slots = set(
            int(idx)
            for idx in np.linspace(
                int(total_slots * 0.15),
                int(total_slots * 0.85),
                num=missing_id_count,
                dtype=int,
            )
        )
    else:
        drop_slots = set()

    rng = np.random.default_rng(seed)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    start_timestamp_us = 1_000_000
    current_timestamp_us = start_timestamp_us
    packet_id = 1000
    packets_written = 0
    missing_ids = 0

    lines: list[str] = []
    for slot in range(total_slots):
        if slot > 0:
            jitter_us = int(rng.integers(-1200, 1201))
            current_timestamp_us += max(1000, nominal_interval_us + jitter_us)

        if slot in drop_slots:
            packet_id += 1
            missing_ids += 1
            continue

        elapsed_s = (current_timestamp_us - start_timestamp_us) / 1_000_000.0
        in_disturbance = disturbance_start_s <= elapsed_s < disturbance_end_s
        if in_disturbance:
            base = 28
            noise_scale = 5
            rssi = -58
        else:
            base = 3
            noise_scale = 1
            rssi = -65

        iq_values: list[int] = []
        for tone in range(64):
            if tone in _LLTF_NULLS:
                iq_values.extend((0, 0))
            else:
                imag = base + int(rng.integers(-noise_scale, noise_scale + 1))
                real = base + 1 + int(rng.integers(-noise_scale, noise_scale + 1))
                iq_values.extend((imag, real))

        lines.append(_format_csi_data_line(packet_id, rssi, current_timestamp_us, iq_values))
        packet_id += 1
        packets_written += 1

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    duration_s = (current_timestamp_us - start_timestamp_us) / 1_000_000.0
    return SyntheticReplaySummary(
        output_path=output_path,
        packets_written=packets_written,
        missing_ids=missing_ids,
        duration_s=duration_s,
        disturbance_start_s=disturbance_start_s,
        disturbance_end_s=disturbance_end_s,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate synthetic CSI_DATA replay logs for pipeline testing only "
            "(does not represent a real fall)."
        )
    )
    parser.add_argument("--out", type=Path, required=True, help="Output replay log path")
    parser.add_argument("--quiet-before", type=float, default=5.0)
    parser.add_argument("--disturbance", type=float, default=1.0)
    parser.add_argument("--quiet-after", type=float, default=6.0)
    parser.add_argument("--rate", type=float, default=90.0)
    parser.add_argument("--missing-ids", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    summary = generate_synthetic_replay(
        args.out,
        quiet_before_s=args.quiet_before,
        disturbance_s=args.disturbance,
        quiet_after_s=args.quiet_after,
        rate_hz=args.rate,
        missing_id_count=args.missing_ids,
        seed=args.seed,
    )
    print(
        f"Wrote {summary.packets_written} synthetic CSI_DATA packets to {summary.output_path} "
        f"(duration={summary.duration_s:.2f}s, missing_ids={summary.missing_ids}; "
        "for pipeline testing only, not a real fall)"
    )


if __name__ == "__main__":
    main()
