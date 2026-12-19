"""Live and replay fall detection entry point."""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from alerts.dispatch import load_config
from alerts.dispatcher import AlertDispatcher
from esp32_stream.normalization import ProgressiveZScoreNormalizer
from esp32_stream.parser import subcarrier_mask
from esp32_stream.reader import CSIReader, CSIReplay
from inference import FallDetector, StreamingFallTracker
from preprocessing.median_filter import apply_median_filter


def packet_amplitudes(packet: dict) -> np.ndarray:
    """Extract 64 LLTF amplitudes and zero the null subcarriers."""
    lltf = packet.get("lltf")
    if lltf is None or len(lltf) != 64:
        raise ValueError("packet does not contain a 64-tone LLTF segment")
    amplitudes = np.abs(lltf).astype(np.float32)
    mask = subcarrier_mask(packet, "lltf")
    if mask is not None:
        amplitudes = np.where(mask, amplitudes, 0.0)
    return amplitudes


class IncrementalCausalResampler:
    """Emit fixed 100 Hz frames at a grid anchored to the first packet."""

    def __init__(self, max_gap_us: float = 100_000.0) -> None:
        self.max_gap_us = max_gap_us
        self.reset()

    def reset(self, gap: bool = False) -> None:
        self._previous_raw_timestamp: int | None = None
        self._previous_unwrapped_timestamp: int | None = None
        self._previous_frame: np.ndarray | None = None
        self._next_grid_timestamp: int | None = None
        if not hasattr(self, "gap_resets"):
            self.gap_resets = 0
        if gap:
            self.gap_resets += 1

    def _unwrap_timestamp(self, timestamp: int) -> int | None:
        if self._previous_unwrapped_timestamp is None:
            return timestamp
        if self._previous_raw_timestamp is None:
            return timestamp
        delta = (timestamp - self._previous_raw_timestamp) & 0xFFFFFFFF
        if delta > 0x80000000:
            delta -= 0x100000000
        unwrapped = self._previous_unwrapped_timestamp + delta
        return unwrapped

    def add_frame(
        self, timestamp: int, frame: np.ndarray
    ) -> tuple[list[np.ndarray], list[float]]:
        frame = np.asarray(frame, dtype=np.float32)
        unwrapped = self._unwrap_timestamp(timestamp)
        if unwrapped is None:
            return [], []

        if self._previous_unwrapped_timestamp is not None:
            delta = unwrapped - self._previous_unwrapped_timestamp
            if delta > self.max_gap_us:
                self.reset(gap=True)
                self._previous_raw_timestamp = timestamp
                self._previous_unwrapped_timestamp = unwrapped
                self._previous_frame = frame
                self._next_grid_timestamp = unwrapped + 10_000
                return [frame.copy()], [float(unwrapped)]

        if self._previous_unwrapped_timestamp is None:
            self._previous_unwrapped_timestamp = unwrapped
            self._previous_raw_timestamp = timestamp
            self._previous_frame = frame
            self._next_grid_timestamp = unwrapped + 10_000
            return [frame.copy()], [float(unwrapped)]

        if unwrapped <= self._previous_unwrapped_timestamp:
            return [], []

        previous_timestamp = self._previous_unwrapped_timestamp
        previous_frame = self._previous_frame
        if previous_frame is None:
            self._previous_unwrapped_timestamp = unwrapped
            self._previous_frame = frame
            return [frame.copy()], [float(unwrapped)]

        emitted_frames: list[np.ndarray] = []
        emitted_times: list[float] = []
        if self._next_grid_timestamp is None:
            self._next_grid_timestamp = previous_timestamp

        while self._next_grid_timestamp <= unwrapped:
            grid = self._next_grid_timestamp
            if grid < previous_timestamp:
                grid = previous_timestamp
            if previous_timestamp == unwrapped:
                fraction = 1.0
            else:
                fraction = (grid - previous_timestamp) / (
                    unwrapped - previous_timestamp
                )
            fraction = min(1.0, max(0.0, fraction))
            interpolated = (
                previous_frame + (frame - previous_frame) * fraction
            ).astype(np.float32)
            emitted_frames.append(interpolated)
            emitted_times.append(float(grid))
            self._next_grid_timestamp += 10_000

        self._previous_unwrapped_timestamp = unwrapped
        self._previous_raw_timestamp = timestamp
        self._previous_frame = frame
        return emitted_frames, emitted_times


class LiveFallDetector:
    def __init__(
        self,
        checkpoint: str = "checkpoints/best_checkpoint_v2.pth",
        window_threshold: float = 0.80,
        min_streak: int = 8,
        streak_mean_threshold: float = 0.85,
        max_gap_ms: float = 100.0,
        detector=None,
        source: str = "live",
        heartbeat_interval_s: float = 5.0,
    ) -> None:
        self.detector = (
            detector
            if detector is not None
            else FallDetector(
                checkpoint_path=checkpoint,
                device="cpu",
                fall_prob_threshold=window_threshold,
            )
        )
        self.normalizer = ProgressiveZScoreNormalizer(
            warmup_frames=100, max_frames=500
        )
        self.tracker = StreamingFallTracker(
            min_consecutive_fall_windows=min_streak,
            streak_prob_threshold=streak_mean_threshold,
        )
        self.max_gap_us = max_gap_ms * 1000.0
        self.source = source
        self.heartbeat_interval_s = heartbeat_interval_s
        self.resampler = IncrementalCausalResampler(max_gap_us=self.max_gap_us)
        self.window_frames: deque[np.ndarray] = deque(maxlen=30)
        self.resets = 0
        self.alert_active = False
        self.streak_active = False
        self.total_windows = 0
        self.inference_seconds = 0.0
        self.fall_probabilities: list[float] = []
        self.packet_count = 0
        self.packet_rate_start = time.perf_counter()
        self.last_status_wall = self.packet_rate_start
        self.last_packet_timestamp: int | None = None
        self.last_gap_resets = 0
        self.window_frame_count = 0
        self.alert_count = 0
        self._prev_stream_ts: int | None = None
        self._stream_elapsed_s = 0.0
        self._last_heartbeat_s = 0.0
        self._pending_events: list[dict[str, object]] = []

    def _make_event(
        self,
        event_type: str,
        p_fall: float | None,
        streak: int | None,
    ) -> dict[str, object]:
        return {
            "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "type": event_type,
            "p_fall": p_fall,
            "streak": streak,
            "source": self.source,
        }

    def pop_events(self) -> list[dict[str, object]]:
        events = list(self._pending_events)
        self._pending_events.clear()
        return events

    def _clear_streak_on_reset(self) -> None:
        self.alert_active = False
        if self.streak_active:
            self.streak_active = False
            self._pending_events.append(self._make_event("alert_cleared", None, 0))

    def reset(self) -> None:
        self._clear_streak_on_reset()
        self.normalizer.reset()
        self.tracker.reset()
        self.window_frames.clear()
        self.window_frame_count = 0
        self.resets += 1

    def add_packet(self, packet: dict) -> dict | None:
        timestamp = int(packet["local_timestamp"])
        if self._prev_stream_ts is None:
            self._prev_stream_ts = timestamp
        else:
            stream_delta = (timestamp - self._prev_stream_ts) & 0xFFFFFFFF
            if stream_delta > 0x80000000:
                stream_delta = 0
            self._stream_elapsed_s += stream_delta / 1_000_000.0
            self._prev_stream_ts = timestamp
            if (
                self.heartbeat_interval_s > 0
                and self._stream_elapsed_s - self._last_heartbeat_s
                >= self.heartbeat_interval_s
            ):
                self._last_heartbeat_s = self._stream_elapsed_s
                self._pending_events.append(self._make_event("heartbeat", None, None))

        frame = packet_amplitudes(packet)
        emitted, _ = self.resampler.add_frame(timestamp, frame)
        if self.resampler.gap_resets != self.last_gap_resets:
            self.reset()
            self.last_gap_resets = self.resampler.gap_resets

        self.packet_count += 1
        last_state: dict | None = None
        for resampled_frame in emitted:
            self.normalizer.add_frame(resampled_frame)
            self.window_frames.append(resampled_frame)
            self.window_frame_count += 1
            if len(self.window_frames) < 30:
                continue
            if (self.window_frame_count - 30) % 5 != 0:
                continue
            try:
                raw_window = np.stack(list(self.window_frames), axis=-1)
                cst_window = raw_window[None, :, :]
                filtered = apply_median_filter(
                    cst_window, window_size=5, time_axis=-1
                )
                normalized, mean, std = self.normalizer.normalize(filtered)
            except ValueError:
                continue

            # FallDetector.predict_window applies self.norm internally via prepare_live_window;
            # pass unnormalized filtered frames + ref_mean/ref_std to avoid double z-scoring.
            window_input = (
                filtered
                if getattr(self.detector, "norm", None) in {"zscore", "legacy"}
                else normalized
            )
            start = time.perf_counter()
            is_fall, fall_prob = self.detector.predict_window(
                window_input,
                filter_window=1,
                apply_filter=False,
                ref_mean=mean,
                ref_std=std,
            )
            elapsed = time.perf_counter() - start
            self.inference_seconds += elapsed
            self.total_windows += 1
            self.fall_probabilities.append(fall_prob)
            last_state = self.tracker.update(is_fall, fall_prob)

            if last_state["alert_triggered"] and not self.alert_active:
                self.alert_active = True
                last_state["alert_started"] = True
                self.alert_count += 1
            elif not last_state["alert_triggered"] and self.alert_active:
                self.alert_active = False
                last_state["alert_started"] = False
            else:
                last_state["alert_started"] = False

            if last_state["alert_triggered"] and not self.streak_active:
                self.streak_active = True
                self._pending_events.append(
                    self._make_event(
                        "fall_alert",
                        float(last_state["fall_prob"]),
                        int(last_state["consecutive_falls"]),
                    )
                )
            elif not last_state["alert_triggered"] and self.streak_active:
                self.streak_active = False
                self._pending_events.append(
                    self._make_event(
                        "alert_cleared",
                        float(last_state["fall_prob"]),
                        int(last_state["consecutive_falls"]),
                    )
                )
        return last_state

    def packet_rate(self) -> float:
        elapsed = max(time.perf_counter() - self.packet_rate_start, 1e-6)
        return self.packet_count / elapsed

    def average_inference_seconds(self) -> float:
        return (
            self.inference_seconds / self.total_windows
            if self.total_windows
            else 0.0
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live/replay WiFi CSI fall detector")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--replay", type=Path)
    source.add_argument("--port")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--checkpoint", default="checkpoints/best_checkpoint_v2.pth")
    parser.add_argument("--window-threshold", type=float, default=0.80)
    parser.add_argument("--min-streak", type=int, default=8)
    parser.add_argument("--streak-mean-threshold", type=float, default=0.85)
    parser.add_argument("--max-gap-ms", type=float, default=100.0)
    parser.add_argument(
        "--alerts-config",
        type=Path,
        default=None,
        help="Optional TOML config for alerts.dispatcher.AlertDispatcher",
    )
    parser.add_argument(
        "--events-out",
        type=Path,
        default=None,
        help="Optional JSONL path to write emitted alert and heartbeat events",
    )
    return parser.parse_args(argv)


def run_stream(
    stream,
    live: LiveFallDetector,
    *,
    dispatcher: AlertDispatcher | None = None,
    events_out: Path | None = None,
) -> list[dict[str, object]]:
    """Run live detection over a CSI stream, optionally dispatching alert events."""
    emit_events = dispatcher is not None or events_out is not None
    emitted: list[dict[str, object]] = []
    events_handle = None
    if events_out is not None:
        events_out = Path(events_out)
        events_out.parent.mkdir(parents=True, exist_ok=True)
        events_handle = events_out.open("a", encoding="utf-8")

    stop_watchdog = threading.Event()
    watchdog_thread: threading.Thread | None = None
    if dispatcher is not None:
        poll_s = min(0.5, max(0.02, dispatcher.watchdog_seconds / 4.0))

        def _watchdog_loop() -> None:
            while not stop_watchdog.is_set():
                dispatcher.check_watchdog()
                stop_watchdog.wait(poll_s)

        watchdog_thread = threading.Thread(target=_watchdog_loop, daemon=True)
        watchdog_thread.start()

    try:
        with stream:
            status_wall = time.perf_counter()
            for packet in stream:
                try:
                    state = live.add_packet(packet)
                except (KeyError, ValueError) as error:
                    print(f"Skipped packet: {error}")
                    continue

                if emit_events:
                    for event in live.pop_events():
                        emitted.append(event)
                        if dispatcher is not None:
                            dispatcher.notify(event)
                        if events_handle is not None:
                            events_handle.write(
                                json.dumps(event, separators=(",", ":")) + "\n"
                            )
                            events_handle.flush()
                elif state is not None:
                    if state.get("alert_started", False):
                        print(
                            f"ALERT P(Fall)={state['fall_prob']:.4f} "
                            f"streak={state['consecutive_falls']} "
                            f"streak_mean={state['current_streak_avg']:.4f}"
                        )

                now = time.perf_counter()
                if now - status_wall >= 1.0:
                    packets_per_second = live.packet_rate()
                    inference_seconds = live.average_inference_seconds()
                    windows_per_second = (
                        live.total_windows / max(now - live.packet_rate_start, 1e-6)
                    )
                    print(
                        f"STATUS packet_rate={packets_per_second:.1f}/s "
                        f"gap_resets={live.resets} "
                        f"windows={live.total_windows} "
                        f"windows/s={windows_per_second:.1f} "
                        f"inference_ms={inference_seconds * 1000:.2f}"
                    )
                    if inference_seconds >= 0.050:
                        print("WARNING: inference cannot keep up with 20 windows/s")
                    status_wall = now

            elapsed = time.perf_counter() - live.packet_rate_start
            fall_range = (
                f"{min(live.fall_probabilities):.6f}-{max(live.fall_probabilities):.6f}"
                if live.fall_probabilities
                else "n/a"
            )
            print(
                f"REPLAY SUMMARY windows={live.total_windows} "
                f"windows/s={live.total_windows / max(elapsed, 1e-6):.1f} "
                f"inference_ms={live.average_inference_seconds() * 1000:.2f} "
                f"P_fall_range={fall_range} "
                f"alerts={live.alert_count} "
                f"gap_resets={live.resets}"
            )
    finally:
        stop_watchdog.set()
        if watchdog_thread is not None:
            watchdog_thread.join(timeout=2.0)
        if events_handle is not None:
            events_handle.close()

    return emitted


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    source = "replay" if args.replay else "live"
    live = LiveFallDetector(
        checkpoint=args.checkpoint,
        window_threshold=args.window_threshold,
        min_streak=args.min_streak,
        streak_mean_threshold=args.streak_mean_threshold,
        max_gap_ms=args.max_gap_ms,
        source=source,
    )
    stream = (
        CSIReplay(args.replay, queue_size=8192)
        if args.replay
        else CSIReader(args.port, baud=args.baud, queue_size=8192)
    )
    dispatcher = (
        AlertDispatcher(load_config(args.alerts_config))
        if args.alerts_config is not None
        else None
    )
    try:
        run_stream(
            stream,
            live,
            dispatcher=dispatcher,
            events_out=args.events_out,
        )
    finally:
        if dispatcher is not None:
            dispatcher.close()


if __name__ == "__main__":
    main()
