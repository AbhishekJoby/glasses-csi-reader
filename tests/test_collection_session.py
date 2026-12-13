"""Synthetic tests for guided collection and exporter-compatible event files."""

import json
import queue
import time
from pathlib import Path

import h5py
import numpy as np

from collection.session import _TimestampUnwrapper, run_guided_session
from esp32_stream.export import _load_events, export_recordings
from esp32_stream.reader import ReaderStats


class _SyntheticStream:
    def __init__(self, count: int, *, delay: float = 0.001):
        self._queue = queue.Queue()
        self._stats = ReaderStats()
        self._delay = delay
        self.stopped = False
        self.thread = self
        for index in range(count):
            self._queue.put(
                {
                    "sig_mode": 0,
                    "bandwidth": 0,
                    "len": 128,
                    "lltf": np.ones(64, dtype=np.complex128) * (index + 1),
                    "local_timestamp": 1_000_000 + index * 10_000,
                    "rssi": -48,
                    "channel": 11,
                    "id": index,
                    "noise_floor": -97,
                }
            )

    @property
    def stats(self):
        return self._stats.snapshot()

    def is_alive(self):
        return not self._queue.empty()

    def start(self):
        return self

    def stop(self):
        self.stopped = True

    def get(self, timeout=None):
        if self._delay:
            time.sleep(self._delay)
        try:
            packet = self._queue.get_nowait()
        except queue.Empty:
            raise queue.Empty from None
        self._stats.record_packet(packet)
        return packet


def test_timestamp_unwrapper_handles_32_bit_wraparound():
    clock = _TimestampUnwrapper()
    assert clock.elapsed_us((1 << 32) - 5_000) == 0
    assert clock.elapsed_us(5_000) == 10_000


def test_guided_session_events_export_one_clip_per_kept_trial(tmp_path):
    recording = tmp_path / "guided.h5"
    stream = _SyntheticStream(1_300)
    answers = iter(["y", "n"])
    result = run_guided_session(
        stream,
        recording,
        person_code="P01",
        environment_id="E01",
        sender_position="shelf",
        receiver_position="desk",
        notes="synthetic only",
        trials=["fall-forward", "sit"],
        input_fn=lambda _prompt: next(answers),
        sleep_fn=lambda _seconds: None,
        cue_fn=lambda: None,
        countdown_seconds=1,
    )

    recording_path, events_path, session_path = result
    assert stream.stopped
    assert recording_path.exists()
    events = json.loads(events_path.read_text(encoding="utf-8"))
    session = json.loads(session_path.read_text(encoding="utf-8"))
    assert len(events) == 1
    assert events[0]["class"] == "Fall"
    assert set(events[0]) == {"start_s", "end_s", "class"}
    assert events[0]["end_s"] - events[0]["start_s"] == 5.1
    assert [item["status"] for item in session["trials"]] == ["kept", "discarded"]

    exported = export_recordings(
        [recording_path],
        tmp_path / "dataset",
        split="train",
        env="E01",
        max_gap_ms=100,
        events=_load_events(events_path),
    )
    assert exported.accepted_clips == len(events)
    assert len(exported.output_paths) == len(events)


def test_guided_session_refuses_to_overwrite_any_output(tmp_path):
    existing = tmp_path / "capture.events.json"
    existing.write_text("[]", encoding="utf-8")
    try:
        run_guided_session(
            _SyntheticStream(800),
            tmp_path / "capture.h5",
            person_code="P01",
            environment_id="E01",
            sender_position="shelf",
            receiver_position="desk",
            notes="",
            trials=["sit"],
            countdown_seconds=1,
        )
    except FileExistsError:
        pass
    else:
        raise AssertionError("existing sidecar must prevent recording")
    assert existing.read_text(encoding="utf-8") == "[]"


def test_keyboard_interrupt_finalizes_valid_files_and_marks_trial_discarded(tmp_path):
    recording = tmp_path / "interrupted.h5"

    def interrupt(_prompt):
        raise KeyboardInterrupt

    paths = run_guided_session(
        _SyntheticStream(900),
        recording,
        person_code="P01",
        environment_id="E01",
        sender_position="shelf",
        receiver_position="desk",
        notes="synthetic only",
        trials=["sit"],
        input_fn=interrupt,
        sleep_fn=lambda _seconds: None,
        cue_fn=lambda: None,
        countdown_seconds=1,
    )

    with h5py.File(paths[0], "r") as h5file:
        assert h5file["CSI_amps"].shape[0] == 52
        assert h5file["CSI_amps"].shape[1] > 2
    assert json.loads(paths[1].read_text(encoding="utf-8")) == []
    session = json.loads(paths[2].read_text(encoding="utf-8"))
    assert session["interrupted"] is True
    assert session["trials"][0]["status"] == "discarded_interrupted"
