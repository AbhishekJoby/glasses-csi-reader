"""Reader, replay, and stats tests that do not require ESP32 hardware."""

import math
import queue
import threading
import time
from collections import deque
from pathlib import Path

import pytest
import serial

from esp32_stream.reader import CSIReader, CSIReplay, ReaderStats

SAMPLE_LOG = Path(__file__).resolve().parents[1] / "samples" / "esp32s3_raw.log"


class FakeSerial:
    """Mimics pyserial: each bytes event becomes available as one arrival, and
    read(size) returns at most size bytes of it."""

    def __init__(self, events=()):
        self._events = deque(events)
        self._buffer = b""
        self._lock = threading.Lock()
        self.closed = threading.Event()
        self.read_sizes = []
        self.buffer_size_requests = []

    @property
    def in_waiting(self):
        with self._lock:
            if not self._buffer and self._events and isinstance(self._events[0], bytes):
                self._buffer = self._events.popleft()
            return len(self._buffer)

    def read(self, size=1):
        with self._lock:
            self.read_sizes.append(size)
            if not self._buffer and self._events:
                event = self._events.popleft()
                if isinstance(event, BaseException):
                    raise event
                self._buffer = event
            chunk, self._buffer = self._buffer[:size], self._buffer[size:]
        if chunk:
            return chunk
        self.closed.wait(0.01)
        return b""

    def set_buffer_size(self, rx_size=4096, tx_size=None):
        self.buffer_size_requests.append(rx_size)

    def close(self):
        self.closed.set()


def _sample_csi_line():
    return next(
        line
        for line in SAMPLE_LOG.read_text(
            encoding="utf-8",
            errors="replace",
        ).splitlines()
        if line.startswith("CSI_DATA,")
    )


def _with_id(line, packet_id):
    fields = line.split(",", 24)
    fields[1] = str(packet_id)
    return ",".join(fields)


def _serial_factory_for(*connections):
    available = deque(connections)

    def create(port, baudrate=921600, timeout=0.25):
        assert port == "fake-port"
        assert baudrate > 0
        assert timeout > 0
        if not available:
            raise AssertionError("Unexpected serial reconnect")
        return available.popleft()

    return create


def _wait_for(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    assert predicate()


def test_reader_reassembles_partial_lines_and_logs_raw_data(tmp_path):
    line = _sample_csi_line()
    encoded = (line + "\r\n").encode("utf-8")
    middle = len(encoded) // 2
    fake = FakeSerial([encoded[:middle], encoded[middle:]])
    raw_log = tmp_path / "captured.log"

    with CSIReader(
        "fake-port",
        raw_log_path=raw_log,
        serial_factory=_serial_factory_for(fake),
    ) as reader:
        packet = reader.get(timeout=2)

    assert packet["id"] == 24206
    assert reader.stats.lines_read == 1
    assert reader.stats.valid_csi == 1
    assert reader.stats.malformed == 0
    assert raw_log.read_bytes() == encoded
    assert not reader.thread.is_alive()


def test_reader_reads_buffered_bursts_in_bulk_not_per_byte():
    line = _sample_csi_line()
    burst = b"".join(
        (_with_id(line, packet_id) + "\r\n").encode() for packet_id in range(1, 4)
    )
    fake = FakeSerial([burst])

    with CSIReader("fake-port", serial_factory=_serial_factory_for(fake)) as reader:
        ids = [reader.get(timeout=2)["id"] for _ in range(3)]
        _wait_for(lambda: reader.stats.lines_read == 3)

    assert ids == [1, 2, 3]
    assert len(burst) in fake.read_sizes
    assert fake.buffer_size_requests and fake.buffer_size_requests[0] > 4096
    assert reader.stats.malformed == 0


def test_reader_caps_single_read_size():
    from esp32_stream.reader import _MAX_READ_BYTES

    line = (_sample_csi_line() + "\n").encode()
    burst = line * (_MAX_READ_BYTES // len(line) + 2)
    fake = FakeSerial([burst])

    with CSIReader(
        "fake-port",
        queue_size=4096,
        serial_factory=_serial_factory_for(fake),
    ) as reader:
        _wait_for(lambda: reader.stats.lines_read == burst.count(b"\n"))

    assert max(fake.read_sizes) == _MAX_READ_BYTES
    assert reader.stats.malformed == 0


def test_stats_report_rolling_byte_rate():
    stats = ReaderStats(rate_window_seconds=2.0)
    stats.record_bytes(500, received_at=10.0)
    stats.record_bytes(1000, received_at=10.5)
    stats.record_bytes(1000, received_at=11.0)

    assert stats.snapshot(now=11.0).bytes_per_second == 2000.0
    assert stats.snapshot(now=13.1).bytes_per_second == 0.0


def test_reader_reconnects_after_midstream_disconnect():
    line = _sample_csi_line()
    first = FakeSerial(
        [
            (_with_id(line, 1) + "\n").encode(),
            serial.SerialException("simulated unplug"),
        ]
    )
    second = FakeSerial([(_with_id(line, 2) + "\n").encode()])
    reader = CSIReader(
        "fake-port",
        reconnect_initial=0.01,
        reconnect_max=0.02,
        serial_factory=_serial_factory_for(first, second),
    )
    with reader:
        assert reader.get(timeout=2)["id"] == 1
        assert reader.get(timeout=2)["id"] == 2

    assert reader.stats.valid_csi == 2
    assert not reader.thread.is_alive()
    assert first.closed.is_set()
    assert second.closed.is_set()


def test_full_queue_drops_oldest_packet():
    line = _sample_csi_line()
    packets = [(_with_id(line, packet_id) + "\n").encode() for packet_id in range(4)]
    fake = FakeSerial(packets)
    reader = CSIReader(
        "fake-port",
        queue_size=2,
        serial_factory=_serial_factory_for(fake),
    )
    with reader:
        _wait_for(lambda: reader.stats.valid_csi == 4)
        assert reader.stats.queue_drops == 2
        assert reader.get(timeout=0.2)["id"] == 2
        assert reader.get(timeout=0.2)["id"] == 3


def test_reader_counts_malformed_and_non_csi_lines():
    line = _sample_csi_line()
    fake = FakeSerial(
        [
            (line[:-10] + "\n").encode(),
            b"I (999) csi_recv: status\n",
            (_with_id(line, 5) + "\n").encode(),
        ]
    )
    reader = CSIReader(
        "fake-port",
        serial_factory=_serial_factory_for(fake),
    )
    with reader:
        assert reader.get(timeout=2)["id"] == 5

    stats = reader.stats
    assert stats.lines_read == 3
    assert stats.malformed == 1
    assert stats.non_csi == 1
    assert stats.valid_csi == 1


def test_unknown_format_is_counted_and_not_enqueued():
    fields = _sample_csi_line().split(",", 24)
    fields[7] = "0"
    unknown_line = ",".join(fields)
    fake = FakeSerial([(unknown_line + "\n").encode()])
    reader = CSIReader(
        "fake-port",
        serial_factory=_serial_factory_for(fake),
    )
    with reader:
        _wait_for(lambda: reader.stats.unsupported_formats == 1)
        with pytest.raises(queue.Empty):
            reader.get(timeout=0.05)

    assert reader.stats.valid_csi == 1
    assert reader.stats.unsupported_formats == 1


def test_replay_and_sample_id_timestamp_statistics():
    parsed_packets = []
    replay = CSIReplay(SAMPLE_LOG, queue_size=2500)
    with replay:
        parsed_packets = list(replay)

    stats = replay.stats
    timestamps = [packet["local_timestamp"] for packet in parsed_packets]
    elapsed_seconds = (timestamps[-1] - timestamps[0]) / 1_000_000
    effective_rate = (len(timestamps) - 1) / elapsed_seconds
    timestamp_deltas = [b - a for a, b in zip(timestamps, timestamps[1:])]

    assert len(parsed_packets) == 2234
    assert stats.lines_read == 4469
    assert stats.valid_csi == 2234
    assert stats.non_csi == 2235
    assert stats.id_gaps == 491
    assert stats.id_gap_events == 384
    assert stats.longest_id_gap == 4
    assert stats.id_wraps == 0
    assert stats.unsupported_formats == 0
    assert all(delta > 0 for delta in timestamp_deltas)
    assert max(timestamp_deltas) == 55023
    assert math.isclose(effective_rate, 74.5974, abs_tol=0.001)


def test_stats_handle_id_wrap_and_calculate_rolling_rate():
    stats = ReaderStats(rate_window_seconds=2.0)
    stats.record_packet({"id": (1 << 32) - 1}, received_at=10.0)
    stats.record_packet({"id": 0}, received_at=10.5)
    stats.record_packet({"id": 2}, received_at=11.0)

    snapshot = stats.snapshot(now=11.0)
    assert snapshot.id_wraps == 1
    assert snapshot.id_gaps == 1
    assert snapshot.longest_id_gap == 1
    assert snapshot.packets_per_second == 2.0
    assert stats.snapshot(now=13.1).packets_per_second == 0.0
