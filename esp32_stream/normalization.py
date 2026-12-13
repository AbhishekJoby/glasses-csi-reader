"""Replaceable normalization used by the live CSI detector."""

from collections import deque

import numpy as np


class RollingZScoreNormalizer:
    """Causal scalar z-score over at most the latest 500 raw frames."""

    def __init__(self, warmup_frames: int = 100, max_frames: int = 500) -> None:
        if warmup_frames < 1 or max_frames < 1:
            raise ValueError("warmup_frames and max_frames must be positive")
        self.warmup_frames = warmup_frames
        self.max_frames = max_frames
        self.raw_frames: deque[np.ndarray] = deque(maxlen=max_frames)

    def reset(self) -> None:
        self.raw_frames.clear()

    def add_frame(self, frame: np.ndarray) -> None:
        frame = np.asarray(frame, dtype=np.float32)
        if frame.ndim != 2 or frame.shape[0] != 64:
            raise ValueError(f"expected raw frame shaped (64, 1), got {frame.shape}")
        self.raw_frames.append(frame)

    def normalize(self, window_filtered: np.ndarray) -> tuple[np.ndarray, float, float]:
        if len(self.raw_frames) < self.warmup_frames:
            raise ValueError(
                f"normalizer needs at least {self.warmup_frames} frames"
            )
        raw = np.asarray(list(self.raw_frames), dtype=np.float32)
        raw = np.transpose(raw, (1, 0, 2)) if raw.ndim == 3 else np.transpose(raw, (1, 0))
        mean = float(raw.mean())
        std = float(raw.std())
        normalized = (np.asarray(window_filtered, dtype=np.float32) - mean) / (
            std + 1e-6
        )
        return normalized, mean, std


class ProgressiveZScoreNormalizer:
    """Causal scalar z-score over available frames, capped at 500 frames."""

    def __init__(self, warmup_frames: int = 100, max_frames: int = 500) -> None:
        if warmup_frames < 1 or max_frames < 1:
            raise ValueError("warmup_frames and max_frames must be positive")
        self.warmup_frames = warmup_frames
        self.max_frames = max_frames
        self.raw_frames: deque[np.ndarray] = deque(maxlen=max_frames)

    def reset(self) -> None:
        self.raw_frames.clear()

    def add_frame(self, frame: np.ndarray) -> None:
        frame = np.asarray(frame, dtype=np.float32)
        if frame.ndim == 1 and frame.shape == (64,):
            frame = frame[:, None]
        if frame.shape != (64, 1):
            raise ValueError(f"expected raw frame shaped (64,) or (64, 1), got {frame.shape}")
        self.raw_frames.append(frame)

    def normalize(self, window_filtered: np.ndarray) -> tuple[np.ndarray, float, float]:
        if len(self.raw_frames) < self.warmup_frames:
            raise ValueError(
                f"normalizer needs at least {self.warmup_frames} frames"
            )
        raw = np.asarray(list(self.raw_frames), dtype=np.float32)
        mean = float(raw.mean())
        std = float(raw.std())
        normalized = (np.asarray(window_filtered, dtype=np.float32) - mean) / (
            std + 1e-6
        )
        return normalized, mean, std
