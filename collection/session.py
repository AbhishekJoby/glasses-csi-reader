"""Guided fall/non-fall trial collection for ESP32 CSI recordings."""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from esp32_stream.parser import is_supported_format, subcarrier_mask
from esp32_stream.reader import CSIReader, CSIReplay
from esp32_stream.record import record_stream

_TIMESTAMP_MODULUS = 1 << 32
_EVENT_PRE_CUE_S = 1.5
_EVENT_DURATION_S = 5.1
_EVENT_POST_CUE_S = _EVENT_DURATION_S - _EVENT_PRE_CUE_S

TRIAL_TYPES: dict[str, tuple[str, str]] = {
    "fall-forward": ("Fall", "Fall forward onto the crash mat"),
    "fall-backward": ("Fall", "Fall backward onto the crash mat"),
    "fall-sideways": ("Fall", "Fall sideways onto the crash mat"),
    "sit": ("Nonfall", "Sit down"),
    "stand": ("Nonfall", "Stand up"),
    "walk": ("Nonfall", "Walk across the room"),
    "pick-up-object": ("Nonfall", "Pick up an object"),
    "lie-down": ("Nonfall", "Lie down on purpose"),
    "empty-room": ("Nonfall", "Leave the monitored area empty"),
}


class _TimestampUnwrapper:
    def __init__(self) -> None:
        self.origin: int | None = None
        self.previous: int | None = None
        self.wraps = 0

    def elapsed_us(self, timestamp: int) -> int:
        if (
            self.previous is not None
            and timestamp < self.previous
            and self.previous > 3 * (_TIMESTAMP_MODULUS // 4)
            and timestamp < _TIMESTAMP_MODULUS // 4
        ):
            self.wraps += 1
        unwrapped = timestamp + self.wraps * _TIMESTAMP_MODULUS
        if self.origin is None:
            self.origin = unwrapped
        self.previous = timestamp
        return unwrapped - self.origin


class _ObservedStream:
    """Pass packets through to record_stream while tracking recorded CSI time."""

    def __init__(self, source, segment: str = "lltf") -> None:
        self.source = source
        self.segment = segment
        self._clock = _TimestampUnwrapper()
        self._channel_count: int | None = None
        self._latest_elapsed_us: int | None = None
        self._condition = threading.Condition()

    @property
    def stats(self):
        return self.source.stats

    @property
    def thread(self):
        return self.source.thread

    @property
    def latest_elapsed_us(self) -> int | None:
        with self._condition:
            return self._latest_elapsed_us

    def start(self):
        return self.source.start()

    def stop(self) -> None:
        self.source.stop()

    def _will_record(self, packet: dict) -> bool:
        if not is_supported_format(packet):
            return False
        values = packet.get(self.segment)
        mask = subcarrier_mask(packet, self.segment)
        if values is None or mask is None:
            return False
        values = np.asarray(values)
        if values.ndim != 1 or values.shape != mask.shape:
            return False
        if self._channel_count is not None and values.size != self._channel_count:
            return False
        self._channel_count = int(values.size)
        return True

    def get(self, timeout: float | None = None) -> dict:
        packet = self.source.get(timeout=timeout)
        if self._will_record(packet):
            elapsed = self._clock.elapsed_us(int(packet["local_timestamp"]))
            with self._condition:
                self._latest_elapsed_us = elapsed
                self._condition.notify_all()
        return packet

    def wait_until(self, elapsed_us: int, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        with self._condition:
            while self._latest_elapsed_us is None or self._latest_elapsed_us < elapsed_us:
                queue_has_packets = not self.source._queue.empty()
                thread = self.thread
                thread_has_started = not hasattr(thread, "ident") or thread.ident is not None
                if thread_has_started and not thread.is_alive() and not queue_has_packets:
                    return False
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(min(remaining, 0.1))
            return True


@dataclass
class _RecorderOutcome:
    result: object | None = None
    error: BaseException | None = None


def _play_cue() -> None:
    try:
        import winsound

        winsound.MessageBeep(winsound.MB_OK)
    except (ImportError, RuntimeError):
        print("\a", end="", flush=True)


def _atomic_publish(temp_path: Path, destination: Path) -> None:
    """Create destination without replacing a file that appeared meanwhile."""
    os.link(temp_path, destination)
    temp_path.unlink()


def _write_json_temp(path: Path, value: object) -> Path:
    temp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temp_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return temp_path


def run_guided_session(
    stream,
    output_path: Path | str,
    *,
    person_code: str,
    environment_id: str,
    sender_position: str,
    receiver_position: str,
    notes: str,
    trials: Sequence[str],
    input_fn: Callable[[str], str] = input,
    sleep_fn: Callable[[float], None] = time.sleep,
    cue_fn: Callable[[], None] = _play_cue,
    countdown_seconds: int = 3,
) -> tuple[Path, Path, Path]:
    """Record one session and publish its HDF5, event, and metadata sidecars."""
    output_path = Path(output_path)
    if output_path.suffix.lower() != ".h5":
        raise ValueError("output path must end in .h5")
    if not re.fullmatch(r"P\d{2,}", person_code):
        raise ValueError("person code must look like P01; do not enter a name")
    if not re.fullmatch(r"E\d{2,}", environment_id):
        raise ValueError("environment ID must look like E01")
    if not sender_position.strip() or not receiver_position.strip():
        raise ValueError("sender and receiver positions are required")
    if not trials or any(trial not in TRIAL_TYPES for trial in trials):
        raise ValueError("choose one or more supported trial types")
    if countdown_seconds < 1:
        raise ValueError("countdown must be at least one second")

    events_path = output_path.with_name(f"{output_path.stem}.events.json")
    session_path = output_path.with_name(f"{output_path.stem}.session.json")
    for target in (output_path, events_path, session_path):
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite existing file: {target}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temp_h5 = output_path.with_name(f".{output_path.stem}.{uuid.uuid4().hex}.tmp.h5")
    observed = _ObservedStream(stream)
    outcome = _RecorderOutcome()

    def record_worker() -> None:
        try:
            outcome.result = record_stream(observed, temp_h5, segment="lltf")
        except BaseException as error:
            outcome.error = error

    recorder = threading.Thread(target=record_worker, name="CSI-recording", daemon=True)
    recorder.start()

    kept_events: list[dict] = []
    trial_results: list[dict] = []
    last_cue_us: int | None = None
    interrupted = False
    session_error: BaseException | None = None
    active_trial_key: str | None = None
    try:
        print("Waiting for a 1.5-second CSI baseline before the first cue.")
        if not observed.wait_until(1_500_000, timeout=30.0):
            raise RuntimeError("CSI source ended before the baseline was recorded")

        for trial_key in trials:
            active_trial_key = trial_key
            class_name, instruction = TRIAL_TYPES[trial_key]
            earliest_cue_us = 1_500_000 if last_cue_us is None else last_cue_us + 5_100_000
            if not observed.wait_until(earliest_cue_us, timeout=30.0):
                trial_results.append({"trial": trial_key, "status": "not_recorded_source_ended"})
                active_trial_key = None
                break

            print(f"\nNext trial: {instruction}")
            print("Use a crash mat and a spotter for every fall. Stop if anyone is unsure.")
            for count in range(countdown_seconds, 0, -1):
                print(count, flush=True)
                sleep_fn(1.0)

            cue_us = observed.latest_elapsed_us
            if cue_us is None:
                raise RuntimeError("No recorded packet timestamp is available for the cue")
            cue_fn()
            last_cue_us = cue_us
            event_start_s = cue_us / 1_000_000 - _EVENT_PRE_CUE_S
            event_end_s = event_start_s + _EVENT_DURATION_S

            if not observed.wait_until(cue_us + int(_EVENT_POST_CUE_S * 1_000_000), timeout=15.0):
                trial_results.append({
                    "trial": trial_key,
                    "class": class_name,
                    "instruction": instruction,
                    "status": "discarded_source_ended_before_interval_complete",
                    "cue_timestamp_s": cue_us / 1_000_000,
                })
                active_trial_key = None
                break

            keep = input_fn("Keep this trial? [y/N] ").strip().lower() in {"y", "yes"}
            if keep:
                kept_events.append({
                    "start_s": round(event_start_s, 6),
                    "end_s": round(event_end_s, 6),
                    "class": class_name,
                })
                status = "kept"
            else:
                status = "discarded"
            trial_results.append({
                "trial": trial_key,
                "class": class_name,
                "instruction": instruction,
                "status": status,
                "cue_timestamp_s": cue_us / 1_000_000,
            })
            active_trial_key = None
    except KeyboardInterrupt:
        interrupted = True
        if active_trial_key is not None:
            class_name, instruction = TRIAL_TYPES[active_trial_key]
            trial_results.append({
                "trial": active_trial_key,
                "class": class_name,
                "instruction": instruction,
                "status": "discarded_interrupted",
            })
        print("\nStopping and finalizing the current recording.")
    except BaseException as error:
        session_error = error
    finally:
        try:
            observed.stop()
        except BaseException as error:
            session_error = session_error or error
        recorder.join()

    if outcome.error is not None:
        session_error = session_error or outcome.error
    if not temp_h5.exists() or temp_h5.stat().st_size == 0:
        raise RuntimeError("record_stream did not produce a valid HDF5 recording") from session_error

    session_data = {
        "person_code": person_code,
        "environment_id": environment_id,
        "sender_position": sender_position.strip(),
        "receiver_position": receiver_position.strip(),
        "notes": notes,
        "trial_types": list(trials),
        "trials": trial_results,
        "interrupted": interrupted,
        "recording": output_path.name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    temp_events = _write_json_temp(events_path, kept_events)
    temp_session = _write_json_temp(session_path, session_data)
    created: list[Path] = []
    try:
        _atomic_publish(temp_h5, output_path)
        created.append(output_path)
        _atomic_publish(temp_events, events_path)
        created.append(events_path)
        _atomic_publish(temp_session, session_path)
        created.append(session_path)
    except BaseException:
        for path in created:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        for temp_path in (temp_h5, temp_events, temp_session):
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise

    if session_error is not None:
        raise RuntimeError(f"Session finalized with an error: {session_error}") from session_error
    return output_path, events_path, session_path


def _prompt_value(value: str | None, label: str) -> str:
    return value.strip() if value and value.strip() else input(f"{label}: ").strip()


def _prompt_trials() -> list[str]:
    print("Trial options: " + ", ".join(TRIAL_TYPES))
    raw = input("Trials in order (comma-separated): ")
    trials = [item.strip() for item in raw.split(",") if item.strip()]
    if not trials or any(item not in TRIAL_TYPES for item in trials):
        raise ValueError("trial list contains an unknown option")
    return trials


def _powershell_quote(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Guide a labelled CSI collection session.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--port", help="ESP32 receiver serial port")
    source.add_argument("--replay", type=Path, help="Replay a saved raw CSI log")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--out", type=Path, required=True, help="New session .h5 path")
    parser.add_argument("--person", help="Participant code, e.g. P01 (never a name)")
    parser.add_argument("--env", help="Environment ID, e.g. E01")
    parser.add_argument("--sender-position")
    parser.add_argument("--receiver-position")
    parser.add_argument("--notes", default="")
    parser.add_argument("--trials", nargs="+", choices=sorted(TRIAL_TYPES))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        person_code = _prompt_value(args.person, "Person code (e.g. P01)")
        environment_id = _prompt_value(args.env, "Environment ID (e.g. E01)")
        sender_position = _prompt_value(args.sender_position, "Sender position")
        receiver_position = _prompt_value(args.receiver_position, "Receiver position")
        notes = args.notes if args.notes else input("Notes (optional): ").strip()
        trials = args.trials or _prompt_trials()
        stream = (
            CSIReplay(args.replay, queue_size=8192, realtime=True)
            if args.replay is not None
            else CSIReader(args.port, baud=args.baud, queue_size=8192)
        )
        paths = run_guided_session(
            stream,
            args.out,
            person_code=person_code,
            environment_id=environment_id,
            sender_position=sender_position,
            receiver_position=receiver_position,
            notes=notes,
            trials=trials,
        )
    except (FileNotFoundError, FileExistsError, OSError, RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from error
    for path in paths:
        print(path)
    command = " ".join(
        _powershell_quote(argument)
        for argument in (
            "python",
            "-m",
            "esp32_stream.export",
            args.out,
            "--events",
            paths[1],
            "--env",
            environment_id,
            "--split",
            "train",
            "--max-gap-ms",
            "100",
            "--out",
            "DIR",
        )
    )
    print(f"Export command: {command}")


if __name__ == "__main__":
    main()
