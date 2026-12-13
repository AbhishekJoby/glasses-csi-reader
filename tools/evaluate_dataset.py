"""Evaluate a CSI-Bench split with per-window and live-streak rules."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable

from inference import FallDetector, StreamingFallTracker


def confusion(actual: list[int], predicted: list[int]) -> dict[str, float | int]:
    tn = sum(a == 0 and p == 0 for a, p in zip(actual, predicted))
    fp = sum(a == 0 and p == 1 for a, p in zip(actual, predicted))
    fn = sum(a == 1 and p == 0 for a, p in zip(actual, predicted))
    tp = sum(a == 1 and p == 1 for a, p in zip(actual, predicted))
    positives = tp + fn
    negatives = tn + fp
    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "fall_recall": tp / positives if positives else float("nan"),
        "false_alarm_rate": fp / negatives if negatives else float("nan"),
    }


def load_split_rows(
    dataset_root: Path, split: str, allow_missing: bool
) -> tuple[list[tuple[Path, int, str]], list[str], int]:
    split_path = dataset_root / "splits" / f"{split}_id.json"
    metadata_path = dataset_root / "metadata" / "sample_metadata.csv"
    ids = set(json.loads(split_path.read_text(encoding="utf-8")))
    rows: list[tuple[Path, int, str]] = []
    missing: list[str] = []
    requested = 0
    with metadata_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["id"] not in ids or row["device"] != "ESP32":
                continue
            requested += 1
            rel = row["file_path"].replace("\\", "/").lstrip("./")
            recording = dataset_root / rel
            if not recording.is_file():
                missing.append(row["id"])
                continue
            rows.append(
                (
                    recording,
                    1 if row["activity"].lower() == "fall" else 0,
                    row["id"],
                )
            )
    if missing and not allow_missing:
        raise FileNotFoundError(
            f"{split} split is missing {len(missing)} of {requested} ESP32 recordings"
        )
    if not rows:
        raise ValueError(f"No ESP32 recordings found for split {split}")
    return rows, missing, requested


def evaluate(
    detector: FallDetector,
    rows: Iterable[tuple[Path, int, str]],
    min_streak: int,
    streak_mean_threshold: float,
) -> dict:
    window_actual: list[int] = []
    window_predicted: list[int] = []
    recording_actual: list[int] = []
    recording_window_predicted: list[int] = []
    predict_file_actual: list[int] = []
    predict_file_predicted: list[int] = []
    details: list[dict] = []

    for recording, label, recording_id in rows:
        result = detector.predict_file(recording)
        if "error" in result:
            raise ValueError(f"{recording_id}: {result['error']}")
        predictions = [int(window["is_fall"]) for window in result["window_results"]]
        window_actual.extend([label] * len(predictions))
        window_predicted.extend(predictions)

        tracker = StreamingFallTracker(
            min_consecutive_fall_windows=min_streak,
            streak_prob_threshold=streak_mean_threshold,
        )
        live_alert = False
        for window in result["window_results"]:
            state = tracker.update(
                bool(window["is_fall"]), float(window["fall_prob"])
            )
            if state["alert_triggered"]:
                live_alert = True

        recording_actual.append(label)
        recording_window_predicted.append(int(live_alert))
        predict_file_actual.append(label)
        predict_file_predicted.append(
            int(result["final_prediction"] == "FALL DETECTED")
        )
        details.append(
            {
                "id": recording_id,
                "label": label,
                "window_count": len(predictions),
                "live_streak_prediction": int(live_alert),
                "predict_file_prediction": int(
                    result["final_prediction"] == "FALL DETECTED"
                ),
            }
        )

    return {
        "per_window": confusion(window_actual, window_predicted),
        "live_streak_per_recording": confusion(
            recording_actual, recording_window_predicted
        ),
        "predict_file_per_recording": confusion(
            predict_file_actual, predict_file_predicted
        ),
        "recordings": details,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test", "train"], default="test")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", default="checkpoints/best_checkpoint_v2.pth")
    parser.add_argument("--window-threshold", type=float, default=0.80)
    parser.add_argument("--min-streak", type=int, default=8)
    parser.add_argument("--streak-mean-threshold", type=float, default=0.85)
    parser.add_argument("--allow-missing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    detector = FallDetector(
        checkpoint_path=args.checkpoint,
        device="cpu",
        fall_prob_threshold=args.window_threshold,
    )
    rows, missing, requested = load_split_rows(
        args.dataset_root, args.split, args.allow_missing
    )
    report = evaluate(
        detector,
        rows,
        args.min_streak,
        args.streak_mean_threshold,
    )
    report["requested_recording_count"] = requested
    report["missing_recording_ids"] = missing
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
