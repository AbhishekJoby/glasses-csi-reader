"""Live and replay fall detection entry point."""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import numpy as np

from esp32_stream.normalization import RollingZScoreNormalizer
from esp32_stream.parser import subcarrier_mask
from esp32_stream.reader import CSIReader, CSIReplay
from inference import FallDetector, StreamingFallTracker
from preprocessing.resample import resample_csi_amplitudes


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


class LiveFallDetector:
    def __init__(
        self,
        checkpoint: str = "checkpoints/esp32_fall_model.pth",
        window_threshold: float = 0.75,
        min_streak: int = 8,
        streak_mean_threshold: float = 0.85,
        max_gap_ms: float = 100.0,
    ) -> None:
        self.detector = FallDetector(
            checkpoint_path=checkpoint,
            device="cpu",
            fall_prob_threshold=window_threshold,
        )
        self.normalizer = RollingZScoreNormalizer(warmup_frames=100, max_frames=500)
        self.tracker = StreamingFallTracker(
            min_consecutive_fall_windows=min_streak,
            streak_prob_threshold=streak_mean_threshold,
        )
        self.max_gap_us = max_gap_ms * 1000.0
        self.timestamps: deque[int] = deque(maxlen=500)
        self.raw_frames: deque[np.ndarray] = deque(maxlen=500)
        self.resampled_frames: deque[np.ndarray] = deque(maxlen=500)
        self.resampled_timestamps: deque[float] = deque(maxlen=500)
        self.last_timestamp: int | None = None
        self.resets = 0
        self.alert_active = False
        self.total_windows = 0
        self.inference_seconds = 0.0
        self.fall_probabilities: list[float] = []

    def reset(self) -> None:
        self.normalizer.reset()
        self.tracker.reset()
        self.timestamps.clear()
        self.raw_frames.clear()
        self.resampled_frames.clear()
        self.resampled_timestamps.clear()
        self.last_timestamp = None
        self.resets += 1

    def add_packet(self, packet: dict) -> dict | None:
        timestamp = int(packet["local_timestamp"])
        if self.last_timestamp is not None:
            delta = timestamp - self.last_timestamp
            if delta < 0:
                delta += 1 << 32
            if delta * 1.0 > self.max_gap_us:
                self.reset()
        self.last_timestamp = timestamp

        frame = packet_amplitudes(packet)
        self.raw_frames.append(frame[:, None])
        self.timestamps.append(timestamp)
        if len(self.raw_frames) >= 2:
            amplitudes = np.stack(list(self.raw_frames), axis=1)[:, :, 0]
            try:
                resampled, grid = resample_csi_amplitudes(
                    amplitudes,
                    np.asarray(list(self.timestamps), dtype=np.int64),
                    sample_period_us=10_000.0,
                )
            except ValueError:
                return None
            self.resampled_frames = deque(
                (resampled[:, i, None] for i in range(resampled.shape[1])), maxlen=500
            )
            self.resampled_timestamps = deque(grid.tolist(), maxlen=500)

        if len(self.resampled_frames) < 30:
            return None

        raw_window = np.stack(list(self.resampled_frames)[-30:], axis=1)
        if raw_window.shape[-1] < 30:
            return None

        cst = raw_window[:, :, None] if raw_window.ndim == 2 else raw_window
        cst = cst.reshape(64, 30, 1)
        raw_normalizer = np.stack(
            list(self.resampled_frames)[-500:], axis=1
        ).astype(np.float32)
        raw_normalizer = raw_normalizer[:, :, None]
        self.normalizer.raw_frames = deque(
            (raw_normalizer[:, i, :] for i in range(raw_normalizer.shape[1])),
            maxlen=500,
        )
        if len(self.normalizer.raw_frames) < 100:
            return None

        raw_prefix = np.stack(
            list(self.normalizer.raw_frames), axis=1
        ).astype(np.float32)
        mean = float(raw_prefix.mean())
        std = float(raw_prefix.std())

        filtered = cst.transpose(2, 0, 1)
        start = time.perf_counter()
        is_fall, fall_prob = self.detector.predict_window(
            filtered,
            filter_window=5,
            ref_mean=mean,
            ref_std=std,
        )
        elapsed = time.perf_counter() - start
        self.inference_seconds += elapsed
        self.total_windows += 1
        self.fall_probabilities.append(fall_prob)

        state = self.tracker.update(is_fall, fall_prob)
        if state["alert_triggered"] and not self.alert_active:
            self.alert_active = True
        elif not state["alert_triggered"] and self.alert_active:
            self.alert_active = False
        return state


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live/replay WiFi CSI fall detector")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--replay", type=Path)
    source.add_argument("--port")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--checkpoint", default="checkpoints/esp32_fall_model.pth")
    parser.add_argument("--window-threshold", type=float, default=0.75)
    parser.add_argument("--min-streak", type=int, default=8)
    parser.add_argument("--streak-mean-threshold", type=float, default=0.85)
    parser.add_argument("--max-gap-ms", type=float, default=100.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    live = LiveFallDetector(
        checkpoint=args.checkpoint,
        window_threshold=args.window_threshold,
        min_streak=args.min_streak,
        streak_mean_threshold=args.streak_mean_threshold,
        max_gap_ms=args.max_gap_ms,
    )
    stream = (
        CSIReplay(args.replay)
        if args.replay
        else CSIReader(args.port, baud=args.baud)
    )
    with stream:
        for packet in stream:
            try:
                state = live.add_packet(packet)
            except (KeyError, ValueError) as error:
                print(f"Skipped packet: {error}")
                continue
            if state is not None:
                if state["alert_triggered"] and live.alert_active:
                    print(
                        f"ALERT P(Fall)={state['fall_prob']:.4f} "
                        f"streak={state['consecutive_falls']} "
                        f"streak_mean={state['current_streak_avg']:.4f}"
                    )
                    live.alert_active = False


if __name__ == "__main__":
    main()
