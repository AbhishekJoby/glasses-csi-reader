"""Threaded serial and log-replay sources for ESP32 CSI_DATA packets."""

import argparse
import logging
import math
import queue
import threading
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol, TextIO

import serial
from serial.tools import list_ports

from esp32_stream.parser import is_supported_format, parse_csi_line

logger = logging.getLogger(__name__)
_ID_MODULUS = 1 << 32
_ID_HALF_RANGE = 1 << 31
# Largest single serial read; at 921600 baud this is about 0.7 s of data.
_MAX_READ_BYTES = 1 << 16
# Requested OS receive buffer (honoured on Windows only): ~2.8 s at 921600 baud,
# so a brief stall of the reader thread does not overflow the driver.
_DRIVER_RX_BUFFER_BYTES = 1 << 18


class SerialConnection(Protocol):
    """The subset of pyserial's API used by CSIReader."""

    @property
    def in_waiting(self) -> int: ...

    def read(self, size: int = 1) -> bytes: ...

    def close(self) -> None: ...


SerialFactory = Callable[..., SerialConnection]


@dataclass(frozen=True)
class ReaderStatsSnapshot:
    lines_read: int
    valid_csi: int
    malformed: int
    non_csi: int
    id_gaps: int
    id_gap_events: int
    longest_id_gap: int
    id_wraps: int
    queue_drops: int
    unsupported_formats: int
    packets_per_second: float
    bytes_per_second: float = 0.0


class ReaderStats:
    """Thread-safe counters and rolling packet-rate statistics."""

    def __init__(self, rate_window_seconds: float = 5.0) -> None:
        if rate_window_seconds <= 0 or not math.isfinite(rate_window_seconds):
            raise ValueError("rate_window_seconds must be finite and positive")
        self._rate_window_seconds = rate_window_seconds
        self._lock = threading.Lock()
        self._lines_read = 0
        self._valid_csi = 0
        self._malformed = 0
        self._non_csi = 0
        self._id_gaps = 0
        self._id_gap_events = 0
        self._longest_id_gap = 0
        self._id_wraps = 0
        self._queue_drops = 0
        self._unsupported_formats = 0
        self._last_packet_id: int | None = None
        self._packet_times: deque[float] = deque()
        self._byte_chunks: deque[tuple[float, int]] = deque()

    def record_bytes(self, count: int, received_at: float | None = None) -> None:
        received_at = time.monotonic() if received_at is None else received_at
        with self._lock:
            self._byte_chunks.append((received_at, count))
            self._prune_packet_times(received_at)

    def record_line(self) -> None:
        with self._lock:
            self._lines_read += 1

    def record_malformed(self) -> None:
        with self._lock:
            self._malformed += 1

    def record_non_csi(self) -> None:
        with self._lock:
            self._non_csi += 1

    def record_packet(
        self,
        packet: dict,
        received_at: float | None = None,
    ) -> None:
        received_at = time.monotonic() if received_at is None else received_at
        packet_id = int(packet["id"])
        with self._lock:
            self._valid_csi += 1
            previous_id = self._last_packet_id
            if previous_id is not None:
                delta = (packet_id - previous_id) % _ID_MODULUS
                if packet_id < previous_id and delta < _ID_HALF_RANGE:
                    self._id_wraps += 1
                if 1 < delta < _ID_HALF_RANGE:
                    missing = delta - 1
                    self._id_gaps += missing
                    self._id_gap_events += 1
                    self._longest_id_gap = max(self._longest_id_gap, missing)
            self._last_packet_id = packet_id
            self._packet_times.append(received_at)
            self._prune_packet_times(received_at)

    def record_unsupported_format(self) -> None:
        with self._lock:
            self._unsupported_formats += 1

    def record_queue_drop(self) -> None:
        with self._lock:
            self._queue_drops += 1

    def snapshot(self, now: float | None = None) -> ReaderStatsSnapshot:
        now = time.monotonic() if now is None else now
        with self._lock:
            self._prune_packet_times(now)
            rate = 0.0
            if len(self._packet_times) > 1:
                elapsed = self._packet_times[-1] - self._packet_times[0]
                if elapsed > 0:
                    rate = (len(self._packet_times) - 1) / elapsed
            byte_rate = 0.0
            if len(self._byte_chunks) > 1:
                elapsed = self._byte_chunks[-1][0] - self._byte_chunks[0][0]
                if elapsed > 0:
                    # The first chunk arrived at the window start, so it is excluded.
                    total = sum(count for _, count in self._byte_chunks)
                    byte_rate = (total - self._byte_chunks[0][1]) / elapsed
            return ReaderStatsSnapshot(
                lines_read=self._lines_read,
                valid_csi=self._valid_csi,
                malformed=self._malformed,
                non_csi=self._non_csi,
                id_gaps=self._id_gaps,
                id_gap_events=self._id_gap_events,
                longest_id_gap=self._longest_id_gap,
                id_wraps=self._id_wraps,
                queue_drops=self._queue_drops,
                unsupported_formats=self._unsupported_formats,
                packets_per_second=rate,
                bytes_per_second=byte_rate,
            )

    def _prune_packet_times(self, now: float) -> None:
        cutoff = now - self._rate_window_seconds
        while self._packet_times and self._packet_times[0] < cutoff:
            self._packet_times.popleft()
        while self._byte_chunks and self._byte_chunks[0][0] < cutoff:
            self._byte_chunks.popleft()


class _QueuedCSIStream(Iterator[dict]):
    """Shared bounded-queue, lifecycle, parsing, and stats behavior."""

    def __init__(
        self,
        queue_size: int = 256,
        raw_log_path: Path | str | None = None,
        rate_window_seconds: float = 5.0,
    ) -> None:
        if queue_size < 1:
            raise ValueError("queue_size must be positive")
        self._queue: queue.Queue[dict] = queue.Queue(maxsize=queue_size)
        self._raw_log_path = Path(raw_log_path) if raw_log_path is not None else None
        self._raw_log: TextIO | None = None
        self._stats = ReaderStats(rate_window_seconds)
        self._stop_event = threading.Event()
        self._finished = threading.Event()
        self._state_lock = threading.Lock()
        self._start_lock = threading.Lock()
        self._started = False
        self._status = "not_started"
        self._thread = threading.Thread(
            target=self._run_guarded,
            name=f"{type(self).__name__}-thread",
            daemon=True,
        )

    @property
    def stats(self) -> ReaderStatsSnapshot:
        return self._stats.snapshot()

    @property
    def status(self) -> str:
        with self._state_lock:
            return self._status

    @property
    def thread(self) -> threading.Thread:
        """Return the producer thread, primarily for lifecycle monitoring."""
        return self._thread

    def start(self):
        with self._start_lock:
            if self._started:
                return self
            if self._raw_log_path is not None:
                self._raw_log = self._raw_log_path.open(
                    "a",
                    encoding="utf-8",
                    newline="",
                )
            self._started = True
            try:
                self._thread.start()
            except Exception:
                self._started = False
                self._close_raw_log()
                raise
        return self

    def stop(self) -> None:
        self._stop_event.set()
        self._close_source()
        if not self._started:
            self._set_status("stopped")
            return
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout=3.0)
            if self._thread.is_alive():
                raise TimeoutError("CSI reader thread did not stop in time")

    def get(self, timeout: float | None = None) -> dict:
        return self._queue.get(timeout=timeout)

    def __enter__(self):
        return self.start()

    def __exit__(self, *_) -> None:
        self.stop()

    def __iter__(self):
        self.start()
        return self

    def __next__(self) -> dict:
        self.start()
        while True:
            try:
                return self._queue.get(timeout=0.1)
            except queue.Empty:
                if self._finished.is_set():
                    raise StopIteration from None

    def _run_guarded(self) -> None:
        try:
            self._run()
        except Exception:
            logger.exception("%s stopped after an unexpected error", type(self).__name__)
            self._set_status("error")
        finally:
            self._close_raw_log()
            if self.status != "error":
                self._set_status("stopped")
            self._finished.set()

    def _record_line(self, line: str, packet: dict | None = None) -> None:
        self._stats.record_line()
        if packet is None:
            if line.strip().startswith("CSI_DATA,"):
                self._stats.record_malformed()
            else:
                self._stats.record_non_csi()
            return

        self._stats.record_packet(packet)
        if not is_supported_format(packet):
            self._stats.record_unsupported_format()
            return
        self._enqueue(packet)

    def _enqueue(self, packet: dict) -> None:
        try:
            self._queue.put_nowait(packet)
            return
        except queue.Full:
            pass

        try:
            self._queue.get_nowait()
        except queue.Empty:
            return
        self._stats.record_queue_drop()
        self._queue.put_nowait(packet)

    def _write_raw_chunk(self, chunk: bytes) -> None:
        if self._raw_log is not None:
            self._raw_log.write(chunk.decode("utf-8", errors="replace"))

    def _close_raw_log(self) -> None:
        raw_log = self._raw_log
        self._raw_log = None
        if raw_log is None:
            return
        try:
            raw_log.flush()
        except OSError:
            logger.exception("Could not flush raw CSI log")
            self._set_status("error")
        try:
            raw_log.close()
        except OSError:
            logger.exception("Could not close raw CSI log")
            self._set_status("error")

    def _set_status(self, status: str) -> None:
        with self._state_lock:
            self._status = status

    def _close_source(self) -> None:
        pass

    def _run(self) -> None:
        raise NotImplementedError


class CSIReader(_QueuedCSIStream):
    """Read CSI_DATA records from a serial port in a daemon thread."""

    def __init__(
        self,
        port: str,
        baud: int = 921600,
        raw_log_path: Path | str | None = None,
        queue_size: int = 256,
        read_timeout: float = 0.25,
        reconnect_initial: float = 0.25,
        reconnect_max: float = 5.0,
        rate_window_seconds: float = 5.0,
        serial_factory: SerialFactory | None = None,
    ) -> None:
        if not port:
            raise ValueError("port must not be empty")
        if baud < 1:
            raise ValueError("baud must be positive")
        if read_timeout <= 0:
            raise ValueError("read_timeout must be positive")
        if reconnect_initial <= 0 or reconnect_max < reconnect_initial:
            raise ValueError("Reconnect delays must be positive and ordered")
        super().__init__(queue_size, raw_log_path, rate_window_seconds)
        self.port = port
        self.baud = baud
        self.read_timeout = read_timeout
        self.reconnect_initial = reconnect_initial
        self.reconnect_max = reconnect_max
        self._serial_factory = serial_factory or serial.serial_for_url
        self._connection_lock = threading.Lock()
        self._connection: SerialConnection | None = None

    def _run(self) -> None:
        backoff = self.reconnect_initial
        while not self._stop_event.is_set():
            self._set_status("connecting")
            try:
                connection = self._serial_factory(
                    self.port,
                    baudrate=self.baud,
                    timeout=self.read_timeout,
                )
            except (serial.SerialException, OSError) as error:
                if self._stop_event.is_set():
                    break
                self._set_status("reconnecting")
                logger.warning(
                    "Could not open %s (%s); retrying in %.2fs",
                    self.port,
                    error,
                    backoff,
                )
                self._stop_event.wait(backoff)
                backoff = min(self.reconnect_max, backoff * 2)
                continue

            with self._connection_lock:
                self._connection = connection
            self._set_status("connected")
            logger.info("Connected to CSI serial port %s at %d baud", self.port, self.baud)
            self._enlarge_driver_buffer(connection)
            connected_at = time.monotonic()
            pending = bytearray()
            try:
                while not self._stop_event.is_set():
                    # Take everything already buffered in one call. pyserial's
                    # readline() reads one byte per call; with the GUI thread holding
                    # the GIL, that falls seconds behind and backs up the port.
                    # read(1) blocks for up to read_timeout when nothing is waiting.
                    waiting = connection.in_waiting
                    chunk = connection.read(min(max(waiting, 1), _MAX_READ_BYTES))
                    if not chunk:
                        continue
                    self._stats.record_bytes(len(chunk))
                    self._write_raw_chunk(chunk)
                    pending.extend(chunk)
                    self._process_complete_lines(pending)
            except (serial.SerialException, OSError) as error:
                if not self._stop_event.is_set():
                    self._set_status("reconnecting")
                    logger.warning(
                        "Lost CSI serial connection on %s (%s); reconnecting",
                        self.port,
                        error,
                    )
            finally:
                self._process_pending_line(pending)
                self._close_connection(connection)
                with self._connection_lock:
                    if self._connection is connection:
                        self._connection = None

            if not self._stop_event.is_set():
                if time.monotonic() - connected_at >= 30:
                    backoff = self.reconnect_initial
                self._stop_event.wait(backoff)
                backoff = min(self.reconnect_max, backoff * 2)

    def _process_complete_lines(self, pending: bytearray) -> None:
        while True:
            newline = pending.find(b"\n")
            if newline < 0:
                return
            line = bytes(pending[:newline])
            del pending[: newline + 1]
            if line.endswith(b"\r"):
                line = line[:-1]
            decoded = line.decode("utf-8", errors="replace")
            self._record_line(decoded, parse_csi_line(decoded))

    def _process_pending_line(self, pending: bytearray) -> None:
        if pending:
            decoded = bytes(pending).decode("utf-8", errors="replace")
            pending.clear()
            self._record_line(decoded, parse_csi_line(decoded))

    def _enlarge_driver_buffer(self, connection: SerialConnection) -> None:
        set_buffer_size = getattr(connection, "set_buffer_size", None)
        if set_buffer_size is None:
            return
        try:
            set_buffer_size(rx_size=_DRIVER_RX_BUFFER_BYTES)
        except (serial.SerialException, OSError, ValueError):
            logger.debug("Could not enlarge the serial receive buffer", exc_info=True)

    def _close_connection(self, connection: SerialConnection) -> None:
        try:
            connection.close()
        except (serial.SerialException, OSError):
            logger.debug("Error while closing CSI serial connection", exc_info=True)

    def _close_source(self) -> None:
        with self._connection_lock:
            connection = self._connection
        if connection is not None:
            self._close_connection(connection)


class CSIReplay(_QueuedCSIStream):
    """Replay a saved raw serial log through the same parser and queue."""

    def __init__(
        self,
        log_path: Path | str,
        queue_size: int = 256,
        realtime: bool = False,
        speed: float = 1.0,
        rate_window_seconds: float = 5.0,
    ) -> None:
        path = Path(log_path)
        if not path.is_file():
            raise FileNotFoundError(f"CSI replay log does not exist: {path}")
        if speed <= 0 or not math.isfinite(speed):
            raise ValueError("speed must be finite and positive")
        super().__init__(queue_size, rate_window_seconds=rate_window_seconds)
        self.log_path = path
        self.realtime = realtime
        self.speed = speed

    def _run(self) -> None:
        self._set_status("replaying")
        previous_timestamp: int | None = None
        with self.log_path.open("r", encoding="utf-8", errors="replace") as log_file:
            for line in log_file:
                if self._stop_event.is_set():
                    break
                self._stats.record_bytes(len(line.encode("utf-8", errors="replace")))
                packet = parse_csi_line(line)
                if packet is not None and self.realtime:
                    timestamp = int(packet["local_timestamp"])
                    if previous_timestamp is not None:
                        delta = timestamp - previous_timestamp
                        if delta < 0:
                            if (
                                previous_timestamp > 3 * (_ID_MODULUS // 4)
                                and timestamp < _ID_MODULUS // 4
                            ):
                                delta = (timestamp - previous_timestamp) % _ID_MODULUS
                            else:
                                logger.warning(
                                    "CSI replay timestamp moved backwards; resetting pace"
                                )
                                delta = 0
                        if delta > 0 and self._stop_event.wait(
                            delta / 1_000_000 / self.speed
                        ):
                            break
                    previous_timestamp = timestamp
                self._record_line(line, packet)


def available_serial_ports() -> list[tuple[str, str]]:
    """Return serial device names and descriptions for --list-ports."""
    return [(port.device, port.description) for port in list_ports.comports()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Read or replay ESP32 CSI_DATA records.")
    parser.add_argument("--port", help="Serial port, e.g. COM5")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--raw-log", type=Path, help="Optional path for raw serial output")
    parser.add_argument("--list-ports", action="store_true", help="List detected serial ports")
    parser.add_argument("--replay", type=Path, help="Replay a saved raw serial log")
    parser.add_argument(
        "--realtime",
        action="store_true",
        help="Pace replay using local_timestamp deltas",
    )
    parser.add_argument("--speed", type=float, default=1.0, help="Replay speed multiplier")
    parser.add_argument("--queue-size", type=int, default=256)
    args = parser.parse_args()

    if args.list_ports:
        ports = available_serial_ports()
        if ports:
            for device, description in ports:
                print(f"{device}: {description}")
        else:
            print("No serial ports found")
        return
    if args.replay is None and not args.port:
        parser.error("provide --port or --replay")
    if args.replay is not None and args.port:
        parser.error("--port and --replay cannot be used together")
    if args.raw_log is not None and args.replay is not None:
        parser.error("--raw-log is only available with --port")
    if args.realtime and args.replay is None:
        parser.error("--realtime requires --replay")

    stream: _QueuedCSIStream
    if args.replay is not None:
        stream = CSIReplay(
            args.replay,
            queue_size=args.queue_size,
            realtime=args.realtime,
            speed=args.speed,
        )
    else:
        stream = CSIReader(
            args.port,
            baud=args.baud,
            raw_log_path=args.raw_log,
            queue_size=args.queue_size,
        )

    try:
        with stream:
            for packet in stream:
                print(
                    f"id={packet['id']} rssi={packet['rssi']} "
                    f"len={packet['len']} timestamp={packet['local_timestamp']}"
                )
    except KeyboardInterrupt:
        logger.info("Stopping CSI stream")

    stats = stream.stats
    print(
        "lines={0} valid_csi={1} malformed={2} non_csi={3} "
        "id_gaps={4} queue_drops={5} unsupported_formats={6}".format(
            stats.lines_read,
            stats.valid_csi,
            stats.malformed,
            stats.non_csi,
            stats.id_gaps,
            stats.queue_drops,
            stats.unsupported_formats,
        )
    )


if __name__ == "__main__":
    main()
