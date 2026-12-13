from pathlib import Path
import numpy as np
import torch

from models.ted_bilstm_transformer import TedNetBiLSTMTransformer
from preprocessing import (
    load_csi_amplitudes,
    prepare_live_window,
    window_csi_amplitudes,
    window_csi_amplitudes_progressive,
)


class StreamingFallTracker:
    """Stateful temporal streak tracker shared by offline file evaluation and live streams."""

    def __init__(
        self,
        min_consecutive_fall_windows: int = 8,
        streak_prob_threshold: float = 0.85,
        fall_ratio_threshold: float = 0.50,
    ):
        self.min_consecutive_fall_windows = min_consecutive_fall_windows
        self.streak_prob_threshold = streak_prob_threshold
        self.fall_ratio_threshold = fall_ratio_threshold
        self.reset()

    def reset(self) -> None:
        self.consecutive_falls = 0
        self.max_consecutive_falls = 0
        self.current_streak_probs: list[float] = []
        self.max_streak_probs: list[float] = []
        self.fall_probs: list[float] = []
        self.fall_count = 0

    def update(self, is_fall: bool, fall_prob: float) -> dict[str, object]:
        """Record one window prediction and return live streak alert status."""
        self.fall_probs.append(fall_prob)
        if is_fall:
            self.fall_count += 1
            self.consecutive_falls += 1
            self.current_streak_probs.append(fall_prob)
            if self.consecutive_falls > self.max_consecutive_falls:
                self.max_consecutive_falls = self.consecutive_falls
                self.max_streak_probs = list(self.current_streak_probs)
        else:
            self.consecutive_falls = 0
            self.current_streak_probs = []

        current_streak_avg = (
            float(np.mean(self.current_streak_probs))
            if self.current_streak_probs
            else 0.0
        )
        alert_triggered = (
            self.consecutive_falls >= self.min_consecutive_fall_windows
            and current_streak_avg >= self.streak_prob_threshold
        )
        return {
            "is_fall": is_fall,
            "fall_prob": fall_prob,
            "consecutive_falls": self.consecutive_falls,
            "current_streak_avg": current_streak_avg,
            "alert_triggered": alert_triggered,
        }

    def summarize(self) -> dict[str, object]:
        """Compute recording-level Fall / Non-Fall decision from all observed windows."""
        total_windows = len(self.fall_probs)
        mean_fall_prob = float(np.mean(self.fall_probs)) if total_windows else 0.0
        mean_non_fall_prob = float(1.0 - mean_fall_prob)
        fall_ratio = self.fall_count / total_windows if total_windows else 0.0
        streak_avg_prob = (
            float(np.mean(self.max_streak_probs)) if self.max_streak_probs else 0.0
        )

        if (
            self.max_consecutive_falls >= self.min_consecutive_fall_windows
            and streak_avg_prob >= self.streak_prob_threshold
        ) or fall_ratio >= self.fall_ratio_threshold:
            final_prediction = "FALL DETECTED"
            overall_confidence = streak_avg_prob if streak_avg_prob > 0 else mean_fall_prob
        else:
            final_prediction = "NON-FALL"
            overall_confidence = mean_non_fall_prob

        return {
            "total_windows": total_windows,
            "final_prediction": final_prediction,
            "overall_confidence": overall_confidence,
            "fall_prob": mean_fall_prob,
            "non_fall_prob": mean_non_fall_prob,
        }


class FallDetector:
    """Binary Temporal Event Aggregation Engine for WiFi CSI Fall Detection."""

    def __init__(
        self,
        checkpoint_path: str = "checkpoints/best_model.pth",
        device: str = None,
        fall_prob_threshold: float = 0.75,
    ):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.fall_prob_threshold = fall_prob_threshold

        checkpoint = torch.load(
            checkpoint_path, map_location=self.device, weights_only=True
        )
        self.config: dict[str, object] = (
            dict(checkpoint["config"])
            if isinstance(checkpoint, dict) and "config" in checkpoint
            else {}
        )
        state_dict = (
            checkpoint["model_state_dict"]
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
            else (
                checkpoint["state_dict"]
                if isinstance(checkpoint, dict) and "state_dict" in checkpoint
                else checkpoint
            )
        )

        in_channels = int(self.config.get("in_channels", 0))
        if in_channels <= 0:
            in_channels = 1
            for k, v in state_dict.items():
                if "weight" in k and len(v.shape) == 4:
                    in_channels = v.shape[1]
                    break

        num_classes = int(self.config.get("num_classes", 0))
        if num_classes <= 0:
            num_classes = 4
            for k, v in reversed(list(state_dict.items())):
                if "weight" in k and len(v.shape) == 2:
                    num_classes = v.shape[0]
                    break

        self.fall_class_idx = int(
            self.config.get("fall_class_idx", 3 if num_classes == 4 else 1)
        )
        self.norm = str(self.config.get("norm", "legacy" if not self.config else "zscore"))
        self.layout = str(
            self.config.get("layout", "legacy" if not self.config else "cst")
        )
        self.default_window_size = int(self.config.get("window_size", 30))
        self.default_stride = int(self.config.get("stride", 5))
        self.default_filter_window = int(self.config.get("filter_window", 5))
        self.expected_subcarriers = self.config.get("subcarriers")

        self.model = TedNetBiLSTMTransformer(
            in_channels=in_channels,
            cnn_feature_dim=384,
            lstm_hidden_dim=192,
            num_lstm_layers=2,
            nhead=8,
            num_transformer_layers=2,
            num_classes=num_classes,
            dropout=0.3,
        ).to(self.device)

        self.model.load_state_dict(state_dict)
        self.model.eval()

    def predict_window(
        self,
        window_st_or_cst: np.ndarray,
        filter_window: int | None = None,
        apply_filter: bool = True,
        ref_mean: float | None = None,
        ref_std: float | None = None,
    ) -> tuple[bool, float]:
        """Run causal preprocessing and single-window inference for live CSI streams."""
        fw = filter_window if filter_window is not None else self.default_filter_window
        prepared = prepare_live_window(
            window_st_or_cst,
            apply_filter=apply_filter,
            filter_window=fw,
            norm=self.norm,
            ref_mean=ref_mean,
            ref_std=ref_std,
        )
        tensor = (
            torch.from_numpy(prepared)
            .unsqueeze(0)
            .to(device=self.device, dtype=torch.float32)
        )
        with torch.no_grad():
            probs = torch.softmax(self.model(tensor), dim=1).squeeze(0).cpu().numpy()

        f_prob = float(probs[self.fall_class_idx])
        is_fall_pred = (
            int(np.argmax(probs)) == self.fall_class_idx
            and f_prob >= self.fall_prob_threshold
        )
        return is_fall_pred, f_prob

    def predict_file(
        self,
        h5_path: Path,
        window_size: int | None = None,
        stride: int | None = None,
        filter_window: int | None = None,
        min_consecutive_fall_windows: int = None,
    ) -> dict:
        """Processes .h5 recording and returns binary Fall / Non-Fall prediction."""
        h5_path = Path(h5_path)
        if not h5_path.exists():
            raise FileNotFoundError(f"Recording file not found: {h5_path}")

        ws = window_size if window_size is not None else self.default_window_size
        st = stride if stride is not None else self.default_stride
        fw = filter_window if filter_window is not None else self.default_filter_window

        if min_consecutive_fall_windows is None:
            min_consecutive_fall_windows = max(8, int(ws / st) + 2)

        amplitudes = load_csi_amplitudes(h5_path)
        normalization = (
            self.config.get("normalization", {})
            if isinstance(self.config, dict)
            else {}
        )
        progressive = (
            isinstance(normalization, dict)
            and normalization.get("mode") == "progressive"
        )
        if progressive:
            windows, frame_ranges, num_packets = window_csi_amplitudes_progressive(
                amplitudes,
                window_size=ws,
                stride=st,
                filter_window=fw,
            )
        else:
            windows, frame_ranges, num_packets = window_csi_amplitudes(
                amplitudes,
                window_size=ws,
                stride=st,
                apply_filter=True,
                filter_window=fw,
                norm=self.norm,
                layout=self.layout,
                causal_filter=(self.layout == "cst"),
            )

        if not windows:
            return {
                "file_name": h5_path.name,
                "error": f"File has only {num_packets} frames (requires {ws}).",
            }

        batch_tensor = torch.tensor(np.array(windows), dtype=torch.float32).to(
            self.device
        )
        with torch.no_grad():
            logits = self.model(batch_tensor)
            all_probs = torch.softmax(logits, dim=1).cpu().numpy()

        tracker = StreamingFallTracker(
            min_consecutive_fall_windows=min_consecutive_fall_windows
        )
        window_results = []
        for window_idx, ((start_idx, end_idx), probs) in enumerate(
            zip(frame_ranges, all_probs)
        ):
            f_prob = float(probs[self.fall_class_idx])
            is_fall_pred = (
                int(np.argmax(probs)) == self.fall_class_idx
                and f_prob >= self.fall_prob_threshold
            )
            tracker.update(is_fall_pred, f_prob)
            window_results.append(
                {
                    "window_index": window_idx,
                    "start_frame": start_idx,
                    "end_frame": end_idx,
                    "is_fall": is_fall_pred,
                    "fall_prob": f_prob,
                }
            )

        summary = tracker.summarize()
        return {
            "file_name": h5_path.name,
            "total_frames": num_packets,
            "total_windows": summary["total_windows"],
            "final_prediction": summary["final_prediction"],
            "overall_confidence": summary["overall_confidence"],
            "fall_prob": summary["fall_prob"],
            "non_fall_prob": summary["non_fall_prob"],
            "window_results": window_results,
        }