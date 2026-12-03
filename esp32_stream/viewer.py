"""Live and replay visualization for ESP32 CSI streams."""

import argparse
import logging
import math
import queue
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import Normalize
import numpy as np

from esp32_stream.parser import subcarrier_mask
from esp32_stream.reader import CSIReader, CSIReplay, ReaderStatsSnapshot

logger = logging.getLogger(__name__)
_TIMESTAMP_MODULUS = 1 << 32
_REFRESH_INTERVAL_MS = 60
_HEATMAP_BINS_PER_SECOND = 50
_MAX_DRAIN_PER_FRAME = 2048
# Above this share of UART capacity the ESP32's blocking print backs up its Wi-Fi
# receive buffers, so packets are dropped and arrive late.
_SATURATED_LINK_USAGE = 0.9


class CSIStream(Protocol):
    @property
    def stats(self) -> ReaderStatsSnapshot: ...

    @property
    def thread(self) -> "ThreadStatus": ...

    @property
    def status(self) -> str: ...

    def start(self) -> object: ...

    def stop(self) -> None: ...

    def get(self, timeout: float | None = None) -> dict: ...


class ThreadStatus(Protocol):
    def is_alive(self) -> bool: ...


class RollingPacketBuffer:
    """Fixed-capacity NumPy ring for one selected CSI segment."""

    def __init__(self, subcarrier_count: int, capacity: int) -> None:
        if subcarrier_count < 1:
            raise ValueError("subcarrier_count must be positive")
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.subcarrier_count = subcarrier_count
        self.capacity = capacity
        self.amplitudes = np.empty((subcarrier_count, capacity), dtype=np.float32)
        self.timestamps = np.empty(capacity, dtype=np.float64)
        self.rssi = np.empty(capacity, dtype=np.float32)
        self.start = 0
        self.size = 0
        self.overflow_count = 0

    def append(self, timestamp: float, amplitudes: np.ndarray, rssi: float) -> None:
        values = np.asarray(amplitudes, dtype=np.float32)
        if values.shape != (self.subcarrier_count,):
            raise ValueError("amplitudes must match the configured subcarrier count")

        if self.size < self.capacity:
            index = (self.start + self.size) % self.capacity
            self.size += 1
        else:
            index = self.start
            self.start = (self.start + 1) % self.capacity
            self.overflow_count += 1

        self.amplitudes[:, index] = values
        self.timestamps[index] = timestamp
        self.rssi[index] = rssi

    def prune_before(self, timestamp: float) -> None:
        while self.size and self.timestamps[self.start] < timestamp:
            self.start = (self.start + 1) % self.capacity
            self.size -= 1

    def snapshot(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        indices = (self.start + np.arange(self.size)) % self.capacity
        return (
            self.timestamps[indices].copy(),
            self.amplitudes[:, indices].copy(),
            self.rssi[indices].copy(),
        )


def compute_motion_energy(
    amplitudes: np.ndarray,
    timestamps: np.ndarray,
    bin_seconds: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Return mean per-subcarrier temporal standard deviation per time bin."""
    values = np.asarray(amplitudes, dtype=np.float64)
    times = np.asarray(timestamps, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("amplitudes must have shape (subcarriers, samples)")
    if times.ndim != 1 or times.size != values.shape[1]:
        raise ValueError("timestamps must match the samples axis")
    if not math.isfinite(bin_seconds) or bin_seconds <= 0:
        raise ValueError("bin_seconds must be finite and positive")
    if not times.size:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) < 0):
        raise ValueError("timestamps must be finite and nondecreasing")

    origin = math.floor(times[0] / bin_seconds) * bin_seconds
    bin_indices = np.floor((times - origin) / bin_seconds).astype(np.int64)
    centers: list[float] = []
    energy: list[float] = []
    for bin_index in np.unique(bin_indices):
        selected = bin_indices == bin_index
        if np.count_nonzero(selected) < 2:
            continue
        centers.append(origin + (int(bin_index) + 0.5) * bin_seconds)
        energy.append(float(np.mean(np.std(values[:, selected], axis=1))))
    return np.asarray(centers), np.asarray(energy)


def bin_amplitudes_by_time(
    timestamps: np.ndarray,
    amplitudes: np.ndarray,
    window_seconds: float,
    bins_per_second: int = _HEATMAP_BINS_PER_SECOND,
) -> np.ndarray:
    """Average packets into timestamp-aligned display bins; empty bins stay blank."""
    times = np.asarray(timestamps, dtype=np.float64)
    values = np.asarray(amplitudes, dtype=np.float32)
    if values.ndim != 2 or times.ndim != 1 or values.shape[1] != times.size:
        raise ValueError("amplitudes and timestamps have incompatible shapes")
    if not math.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError("window_seconds must be finite and positive")
    if bins_per_second < 1:
        raise ValueError("bins_per_second must be positive")

    bin_count = max(1, int(round(window_seconds * bins_per_second)))
    binned = np.full((values.shape[0], bin_count), np.nan, dtype=np.float32)
    if not times.size:
        return binned

    relative_times = times - times[-1]
    bin_indices = np.floor(
        (relative_times + window_seconds) * bin_count / window_seconds
    ).astype(np.int64)
    valid = (relative_times >= -window_seconds) & (relative_times <= 0)
    bin_indices = np.clip(bin_indices, 0, bin_count - 1)
    totals = np.zeros_like(binned)
    counts = np.zeros(bin_count, dtype=np.int64)
    for sample_index in np.flatnonzero(valid):
        bin_index = bin_indices[sample_index]
        totals[:, bin_index] += values[:, sample_index]
        counts[bin_index] += 1

    populated = counts > 0
    binned[:, populated] = totals[:, populated] / counts[populated]
    return binned


@dataclass
class _ColorScale:
    vmin: float | None = None
    vmax: float | None = None


class _TimestampClock:
    def __init__(self) -> None:
        self.origin: int | None = None
        self.previous: int | None = None
        self.wraps = 0

    def convert(self, timestamp: int) -> float | None:
        if self.previous is not None and timestamp < self.previous:
            if (
                self.previous > 3 * (_TIMESTAMP_MODULUS // 4)
                and timestamp < _TIMESTAMP_MODULUS // 4
            ):
                self.wraps += 1
            else:
                return None

        unwrapped = timestamp + self.wraps * _TIMESTAMP_MODULUS
        if self.origin is None:
            self.origin = unwrapped
        self.previous = timestamp
        return (unwrapped - self.origin) / 1_000_000


class CSILiveViewer:
    """Drain a CSI stream into rolling buffers and update a Matplotlib figure."""

    def __init__(
        self,
        stream: CSIStream,
        segment: str = "lltf",
        window_seconds: float = 10.0,
        subcarrier: int | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        source: str = "LIVE",
        max_drain_per_frame: int = _MAX_DRAIN_PER_FRAME,
    ) -> None:
        if segment not in {"lltf", "htltf"}:
            raise ValueError("segment must be 'lltf' or 'htltf'")
        if not math.isfinite(window_seconds) or window_seconds <= 0:
            raise ValueError("window_seconds must be finite and positive")
        if subcarrier is not None and subcarrier < 0:
            raise ValueError("subcarrier must be nonnegative")
        if (vmin is None) != (vmax is None):
            raise ValueError("vmin and vmax must be provided together")
        if vmin is not None and vmax is not None and vmin >= vmax:
            raise ValueError("vmin must be less than vmax")
        if vmin is not None and vmax is not None and (
            not math.isfinite(vmin) or not math.isfinite(vmax)
        ):
            raise ValueError("vmin and vmax must be finite")
        if max_drain_per_frame < 1:
            raise ValueError("max_drain_per_frame must be positive")

        import matplotlib.pyplot as plt

        self._plt = plt
        self.stream = stream
        self.segment = segment
        self.window_seconds = window_seconds
        self.requested_subcarrier = subcarrier
        self.subcarrier = subcarrier
        self.source = source.upper()
        self.max_drain_per_frame = max_drain_per_frame
        self.ring_capacity = max(256, int(math.ceil(window_seconds * 1000)))
        self.buffer: RollingPacketBuffer | None = None
        self._layout_width: int | None = None
        self._timestamp_clock = _TimestampClock()
        self._missing_segment_packets = 0
        self._bad_timestamp_packets = 0
        self._layout_changes = 0
        self._last_drained = 0
        self._started = False
        self._closed = False
        self._paused = False
        self._animation = None
        self._fixed_color_scale = vmin is not None
        self._color_scale = _ColorScale(vmin, vmax)

        self.figure, axes = plt.subplots(
            5,
            1,
            figsize=(8, 6.4),
            dpi=80,
            sharex=True,
            gridspec_kw={"height_ratios": (2.2, 1, 1, 1, 0.18)},
        )
        self.figure.subplots_adjust(
            left=0.1,
            right=0.97,
            top=0.92,
            bottom=0.08,
            hspace=0.48,
        )
        (
            self.heatmap_axes,
            self.trace_axes,
            self.rssi_axes,
            self.energy_axes,
            self.status_axes,
        ) = axes
        self.heatmap_axes.set_ylabel("Subcarrier index")
        self.trace_axes.set_ylabel("Amplitude")
        self.trace_axes.set_title("Selected subcarrier")
        self.trace_axes.set_ylim(0, 30 if segment == "lltf" else 150)
        self.rssi_axes.set_ylabel("RSSI (dBm)")
        self.rssi_axes.set_title("RSSI")
        self.rssi_axes.set_ylim(-120, 0)
        self.energy_axes.set_ylabel("Amplitude std")
        self.energy_axes.set_title("Motion energy (rough activity indicator)")
        self.energy_axes.set_ylim(0, 30 if segment == "lltf" else 150)
        self.energy_axes.set_xlabel("Time before newest packet (s)")
        self.energy_axes.set_xlim(-window_seconds, 0)
        self.energy_axes.set_xticks(np.linspace(-window_seconds, 0, 6))
        for axes_item in axes:
            axes_item.grid(True, alpha=0.2)

        (self.trace_line,) = self.trace_axes.plot([], [], ".-", linewidth=0.8, markersize=3)
        (self.rssi_line,) = self.rssi_axes.plot([], [], ".-", linewidth=0.8, markersize=3)
        (self.energy_line,) = self.energy_axes.plot([], [], ".-", linewidth=0.8, markersize=3)
        self.heatmap = None
        self.warning_artist = self.heatmap_axes.text(
            0.5,
            0.5,
            "",
            transform=self.heatmap_axes.transAxes,
            ha="center",
            va="center",
            color="darkred",
            fontsize=12,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "darkred"},
        )
        self.pause_artist = self.heatmap_axes.text(
            0.5,
            0.5,
            "PAUSED",
            transform=self.heatmap_axes.transAxes,
            ha="center",
            va="center",
            fontsize=22,
            color="darkred",
            bbox={"facecolor": "white", "alpha": 0.8},
            visible=False,
        )
        self.status_axes.set_axis_off()
        self.status_artist = self.status_axes.text(
            0.01,
            0.5,
            "",
            transform=self.status_axes.transAxes,
            ha="left",
            va="center",
            fontsize=8,
        )
        self.figure.suptitle(
            f"ESP32 CSI {self.segment.upper()} — "
            "Space: pause/resume | S: save PNG | Q: quit"
        )
        self.figure.canvas.mpl_connect("key_press_event", self._on_key)
        self.figure.canvas.mpl_connect("close_event", self._on_close)

    @property
    def paused(self) -> bool:
        return self._paused

    def start(self) -> None:
        if self._closed:
            raise RuntimeError("viewer has already been closed")
        if not self._started:
            self.stream.start()
            self._started = True

    def update(self, frame=None):
        del frame
        if self._closed or self._paused:
            return self._artists()

        self._last_drained = 0
        for _ in range(self.max_drain_per_frame):
            try:
                packet = self.stream.get(timeout=0)
            except queue.Empty:
                break
            self._last_drained += 1
            self._ingest(packet)

        if self.buffer is not None and self.buffer.size:
            latest = self.buffer.timestamps[
                (self.buffer.start + self.buffer.size - 1) % self.buffer.capacity
            ]
            self.buffer.prune_before(latest - self.window_seconds)
            timestamps, amplitudes, rssi = self.buffer.snapshot()
            self._update_plots(timestamps, amplitudes, rssi)

        self._update_status()
        return self._artists()

    def _ingest(self, packet: dict) -> None:
        segment_values = packet.get(self.segment)
        mask = subcarrier_mask(packet, self.segment)
        if segment_values is None or mask is None:
            self._missing_segment_packets += 1
            return

        segment_values = np.asarray(segment_values)
        if segment_values.ndim != 1 or segment_values.shape != mask.shape:
            self._missing_segment_packets += 1
            return

        timestamp = self._timestamp_clock.convert(int(packet["local_timestamp"]))
        if timestamp is None:
            self._bad_timestamp_packets += 1
            return

        amplitudes = np.abs(segment_values[mask]).astype(np.float32)
        if self.buffer is None or amplitudes.size != self._layout_width:
            if self.buffer is not None:
                self._layout_changes += 1
            self._configure_layout(amplitudes.size)
        buffer = self.buffer
        if buffer is not None:
            buffer.append(timestamp, amplitudes, float(packet["rssi"]))

    def _configure_layout(self, subcarrier_count: int) -> None:
        self._layout_width = subcarrier_count
        self.buffer = RollingPacketBuffer(subcarrier_count, self.ring_capacity)
        if self.requested_subcarrier is None:
            self.subcarrier = subcarrier_count // 2
        else:
            self.subcarrier = min(self.requested_subcarrier, subcarrier_count - 1)

        if self.heatmap is not None:
            self.heatmap.remove()
        cmap = self._plt.get_cmap("viridis").with_extremes(bad="#d9dee7")
        if self._fixed_color_scale:
            norm = Normalize(
                vmin=self._color_scale.vmin,
                vmax=self._color_scale.vmax,
            )
        else:
            norm = Normalize(vmin=0.0, vmax=1.0)
            self._color_scale = _ColorScale()
        initial = np.full(
            (
                subcarrier_count,
                max(1, int(round(self.window_seconds * _HEATMAP_BINS_PER_SECOND))),
            ),
            np.nan,
            dtype=np.float32,
        )
        self.heatmap = self.heatmap_axes.imshow(
            initial,
            extent=(-self.window_seconds, 0, -0.5, subcarrier_count - 0.5),
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            cmap=cmap,
            norm=norm,
        )
        self.heatmap_axes.set_ylabel("Subcarrier index")
        scale_label = ""
        if self._fixed_color_scale:
            scale_label = (
                f" | color {self._color_scale.vmin:.1f}–"
                f"{self._color_scale.vmax:.1f}"
            )
        self.heatmap_axes.set_title(
            f"Amplitude heatmap — {self.segment.upper()}, "
            f"{1000 / _HEATMAP_BINS_PER_SECOND:.0f} ms bins{scale_label}"
        )
        self.heatmap_axes.set_ylim(-0.5, subcarrier_count - 0.5)

    def _update_plots(
        self,
        timestamps: np.ndarray,
        amplitudes: np.ndarray,
        rssi: np.ndarray,
    ) -> None:
        heatmap = self.heatmap
        if heatmap is None or self.subcarrier is None:
            return
        latest = timestamps[-1]
        relative_times = timestamps - latest
        binned = bin_amplitudes_by_time(
            timestamps,
            amplitudes,
            self.window_seconds,
        )
        heatmap.set_data(binned)
        heatmap.set_extent(
            (-self.window_seconds, 0, -0.5, amplitudes.shape[0] - 0.5)
        )
        self._update_color_scale(binned)

        trace_index = int(self.subcarrier)
        self.trace_line.set_data(relative_times, amplitudes[trace_index])
        self.trace_axes.set_title(f"Selected subcarrier {trace_index}")
        self.rssi_line.set_data(relative_times, rssi)

        energy_times, energy_values = compute_motion_energy(amplitudes, timestamps)
        self.energy_line.set_data(energy_times - latest, energy_values)
        self.energy_axes.set_xlim(-self.window_seconds, 0)

    def _update_color_scale(self, binned: np.ndarray) -> None:
        if self._fixed_color_scale:
            return
        values = binned[np.isfinite(binned)]
        if not values.size:
            return
        target_min, target_max = np.percentile(values, (5, 95))
        if target_max <= target_min:
            target_min -= 0.5
            target_max += 0.5

        current_min = self._color_scale.vmin
        current_max = self._color_scale.vmax
        if current_min is None or current_max is None:
            smoothed_min, smoothed_max = float(target_min), float(target_max)
        else:
            alpha = 0.2
            smoothed_min = (1 - alpha) * current_min + alpha * float(target_min)
            smoothed_max = (1 - alpha) * current_max + alpha * float(target_max)
        if smoothed_max <= smoothed_min:
            smoothed_max = smoothed_min + 1.0
        self._color_scale = _ColorScale(smoothed_min, smoothed_max)
        heatmap = self.heatmap
        if heatmap is not None:
            heatmap.set_clim(smoothed_min, smoothed_max)
        self.heatmap_axes.set_title(
            f"Amplitude heatmap — {self.segment.upper()}, "
            f"{1000 / _HEATMAP_BINS_PER_SECOND:.0f} ms bins | "
            f"color {smoothed_min:.1f}–{smoothed_max:.1f}"
        )

    def _warning(self) -> str:
        usage = serial_link_usage(
            self.stream.stats.bytes_per_second,
            getattr(self.stream, "baud", None),
        )
        if usage is not None and usage >= _SATURATED_LINK_USAGE:
            return (
                f"Serial link at {100 * usage:.0f}% of capacity: the ESP32 is dropping "
                "and delaying packets. See docs/esp32-firmware.md"
            )
        if self._missing_segment_packets:
            return (
                f"{self._missing_segment_packets} packet(s) lacked the selected "
                f"{self.segment.upper()} segment"
            )
        if self.buffer is None or self.buffer.size == 0:
            stats = self.stream.stats
            if stats.valid_csi or stats.unsupported_formats:
                return (
                    f"No {self.segment.upper()} samples available; "
                    "check packet format and segment selection"
                )
        if self._layout_changes:
            return (
                f"Segment width changed {_layout_changes_text(self._layout_changes)}; "
                "plots reset to avoid mixing bandwidths"
            )
        if self._bad_timestamp_packets:
            return f"Ignored {self._bad_timestamp_packets} out-of-order timestamp(s)"
        return ""

    def _update_status(self) -> None:
        stats = self.stream.stats
        received = stats.valid_csi
        missing_percent = (
            100 * stats.id_gaps / (received + stats.id_gaps)
            if received + stats.id_gaps
            else 0.0
        )
        reader_status = getattr(self.stream, "status", "")
        suffix = f" | {reader_status}" if reader_status else ""
        pause = " | PAUSED" if self._paused else ""
        link = f"{stats.bytes_per_second / 1000:.1f} kB/s"
        usage = serial_link_usage(
            stats.bytes_per_second,
            getattr(self.stream, "baud", None),
        )
        if usage is not None:
            link += f" ({100 * usage:.0f}% of link)"
        self.status_artist.set_text(
            f"{stats.packets_per_second:.1f} pkt/s | "
            f"{link} | "
            f"missing IDs {missing_percent:.1f}% | "
            f"queue drops {stats.queue_drops} | "
            f"malformed {stats.malformed} | "
            f"unsupported {stats.unsupported_formats} | "
            f"{self.source}{suffix}{pause}"
        )
        self.warning_artist.set_text(self._warning())

    def _artists(self) -> tuple:
        artists = [
            self.trace_line,
            self.rssi_line,
            self.energy_line,
            self.warning_artist,
            self.pause_artist,
            self.status_artist,
            self.heatmap_axes.title,
        ]
        if self.heatmap is not None:
            artists.append(self.heatmap)
        return tuple(artists)

    def _on_key(self, event) -> None:
        if event.key in {" ", "space"}:
            self._paused = not self._paused
            self.pause_artist.set_visible(self._paused)
            if not self._paused:
                self.update()
            self.figure.canvas.draw_idle()
        elif event.key == "s":
            self.save_snapshot()
        elif event.key in {"q", "escape"}:
            self.close()
            self._plt.close(self.figure)

    def _on_close(self, event) -> None:
        del event
        self.close()

    def save_snapshot(self, path: Path | str | None = None) -> Path:
        if path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = Path(f"csi_snapshot_{timestamp}.png")
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.figure.savefig(output_path, dpi=130)
        print(f"Saved snapshot: {output_path.resolve()}")
        return output_path

    def run(self) -> None:
        from matplotlib.animation import FuncAnimation

        self.start()
        try:
            self._animation = FuncAnimation(
                self.figure,
                self.update,
                interval=_REFRESH_INTERVAL_MS,
                blit=True,
                cache_frame_data=False,
            )
            self._plt.show()
        except KeyboardInterrupt:
            logger.info("Stopping CSI viewer")
        finally:
            self.close()

    def render_snapshot(
        self,
        path: Path | str,
        minimum_frames: int = 10,
        timeout_seconds: float = 120.0,
    ) -> float:
        """Replay to completion headlessly and save the final rolling view."""
        self.start()
        started = time.monotonic()
        artists = []
        try:
            self.update(0)
            artists = list(self._artists())
            for artist in artists:
                artist.set_animated(True)
            canvas = self.figure.canvas
            use_blit = isinstance(canvas, FigureCanvasAgg)
            background = None
            if use_blit:
                canvas.draw()
                background = canvas.copy_from_bbox(self.figure.bbox)

            frame_count = 0
            next_frame = started
            while True:
                if frame_count:
                    self.update(frame_count)
                if use_blit and background is not None:
                    canvas.restore_region(background)
                    for artist in self._artists():
                        if artist.axes is not None:
                            artist.axes.draw_artist(artist)
                        else:
                            self.figure.draw_artist(artist)
                    canvas.blit(self.figure.bbox)
                else:
                    canvas.draw()
                frame_count += 1

                finished = (
                    not self.stream.thread.is_alive() and self._last_drained == 0
                )
                if finished and frame_count >= minimum_frames:
                    break
                if time.monotonic() - started > timeout_seconds:
                    raise TimeoutError("CSI replay did not finish before snapshot timeout")

                next_frame += _REFRESH_INTERVAL_MS / 1000
                time.sleep(max(0.0, next_frame - time.monotonic()))

            elapsed = time.monotonic() - started
            for artist in self._artists():
                artist.set_animated(False)
            canvas.draw()
            self.save_snapshot(path)
            return (frame_count - 1) / elapsed if elapsed > 0 else 0.0
        finally:
            for artist in artists:
                artist.set_animated(False)
            self.close()

    def close(self) -> None:
        if self._closed:
            return
        if self._started:
            self.stream.stop()
        self._closed = True


def _layout_changes_text(count: int) -> str:
    return f"{count} time" + ("" if count == 1 else "s")


def serial_link_usage(bytes_per_second: float, baud: int | None) -> float | None:
    """Return the fraction of an 8N1 UART's capacity in use, or None if unknown."""
    if not baud or baud <= 0:
        return None
    # 8N1 framing sends 10 bits per byte.
    return bytes_per_second * 10 / baud


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Display live or replayed ESP32 CSI amplitude and activity traces."
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--port", help="Serial port, e.g. COM5")
    source_group.add_argument("--replay", type=Path, help="Replay a saved raw CSI log")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--speed", type=float, default=1.0, help="Replay speed multiplier")
    parser.add_argument(
        "--segment",
        choices=("lltf", "htltf"),
        default="lltf",
        help="CSI segment to display (default: lltf)",
    )
    parser.add_argument(
        "--window",
        type=float,
        default=10.0,
        help="Rolling display window in seconds (default: 10)",
    )
    parser.add_argument(
        "--subcarrier",
        type=int,
        help="Subcarrier index for the amplitude trace (default: middle)",
    )
    parser.add_argument("--vmin", type=float, help="Fixed heatmap color minimum")
    parser.add_argument("--vmax", type=float, help="Fixed heatmap color maximum")
    parser.add_argument(
        "--snapshot",
        type=Path,
        help="Replay to completion headlessly and save a PNG snapshot",
    )
    args = parser.parse_args(argv)
    if args.baud < 1:
        parser.error("--baud must be positive")
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be finite and positive")
    if not math.isfinite(args.window) or args.window <= 0:
        parser.error("--window must be finite and positive")
    if args.subcarrier is not None and args.subcarrier < 0:
        parser.error("--subcarrier must be nonnegative")
    if (args.vmin is None) != (args.vmax is None):
        parser.error("--vmin and --vmax must be specified together")
    if args.vmin is not None and args.vmin >= args.vmax:
        parser.error("--vmin must be less than --vmax")
    if args.snapshot is not None and args.replay is None:
        parser.error("--snapshot requires --replay")
    if args.port is not None and args.speed != 1.0:
        parser.error("--speed applies only to replay")
    return args


def main(argv: list[str] | None = None) -> None:
    parser_args = parse_args(argv)
    if parser_args.snapshot is not None:
        matplotlib.use("Agg", force=True)

    try:
        if parser_args.replay is not None:
            stream = CSIReplay(
                parser_args.replay,
                queue_size=8192,
                realtime=True,
                speed=parser_args.speed,
            )
            source = "REPLAY"
        else:
            stream = CSIReader(
                parser_args.port,
                baud=parser_args.baud,
                queue_size=1024,
            )
            source = "LIVE"

        viewer = CSILiveViewer(
            stream,
            segment=parser_args.segment,
            window_seconds=parser_args.window,
            subcarrier=parser_args.subcarrier,
            vmin=parser_args.vmin,
            vmax=parser_args.vmax,
            source=source,
        )
        if parser_args.snapshot is not None:
            frame_rate = viewer.render_snapshot(parser_args.snapshot)
            print(f"Rendered at {frame_rate:.1f} FPS")
        else:
            viewer.run()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
