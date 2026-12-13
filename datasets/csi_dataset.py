import csv
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

from preprocessing import load_csi_recording, window_csi_amplitudes


def load_split_recordings(
    input_dir: Path,
    device_filter: str = "ESP32",
    val_ratio: float = 0.2,
    seed: int = 42,
    max_files: int | None = None,
) -> tuple[list[Path], list[Path]]:
    """Resolve train and validation .h5 file lists at the recording level (no window leakage)."""
    input_dir = Path(input_dir)
    metadata_csv = input_dir / "metadata" / "sample_metadata.csv"
    train_split_json = input_dir / "splits" / "train_id.json"
    val_split_json = input_dir / "splits" / "val_id.json"

    if metadata_csv.is_file() and train_split_json.is_file() and val_split_json.is_file():
        with open(train_split_json, "r", encoding="utf-8") as f:
            train_ids = set(json.load(f))
        with open(val_split_json, "r", encoding="utf-8") as f:
            val_ids = set(json.load(f))

        train_files: list[Path] = []
        val_files: list[Path] = []
        with open(metadata_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if device_filter != "all" and row.get("device") != device_filter:
                    continue
                rel_path = row["file_path"].lstrip("./").lstrip(".\\")
                full_path = input_dir / rel_path
                if not full_path.is_file():
                    continue
                rec_id = row["id"]
                if rec_id in train_ids:
                    train_files.append(full_path)
                elif rec_id in val_ids:
                    val_files.append(full_path)

        if train_files and val_files:
            train_files = sorted(train_files)
            val_files = sorted(val_files)
            if max_files is not None:
                rng = random.Random(seed)
                rng.shuffle(train_files)
                rng.shuffle(val_files)
                train_limit = max(1, int(max_files * 0.8))
                val_limit = max(1, max_files - train_limit)
                return sorted(train_files[:train_limit]), sorted(val_files[:val_limit])
            return train_files, val_files

    all_files = sorted(input_dir.rglob("*.h5"))
    if device_filter != "all":
        marker = f"device_{device_filter}".lower()
        all_files = [p for p in all_files if marker in str(p).lower()]
    if max_files is not None:
        all_files = all_files[:max_files]
    if len(all_files) < 2:
        raise FileNotFoundError(
            f"Need at least 2 .h5 recordings under '{input_dir}' (device_filter={device_filter})"
        )

    shuffled = list(all_files)
    random.Random(seed).shuffle(shuffled)
    val_count = max(1, int(len(shuffled) * val_ratio))
    return sorted(shuffled[val_count:]), sorted(shuffled[:val_count])


class H5CSIDataset(Dataset):
    """PyTorch Dataset that loads .h5 recordings, filters, normalizes, and builds
    sliding windows formatted as (Antennas, Subcarriers, Time_Steps).
    """

    def __init__(
        self,
        h5_files: list[Path],
        window_size: int = 30,
        stride: int = 5,
        apply_filter: bool = True,
        filter_window: int = 5,
        norm: str = "zscore",
        layout: str = "cst",
        causal_filter: bool = True,
        binary_labels: bool = True,
    ):
        self.window_size = window_size
        self.stride = stride
        self.binary_labels = binary_labels

        self.samples = []
        self.labels = []

        self._process_h5_files(
            h5_files,
            apply_filter=apply_filter,
            filter_window=filter_window,
            norm=norm,
            layout=layout,
            causal_filter=causal_filter,
        )

        if len(self.samples) > 0:
            self.samples = torch.tensor(
                np.array(self.samples), dtype=torch.float32
            )
            self.labels = torch.tensor(np.array(self.labels), dtype=torch.long)

            unique, counts = np.unique(self.labels.numpy(), return_counts=True)
            class_counts = {int(k): int(v) for k, v in zip(unique, counts)}
            print(f"Loaded class distribution across windows: {class_counts}")
        else:
            raise ValueError("No valid windowed samples extracted from HDF5 files.")

    def _extract_label(self, h5_path: Path, attrs: dict[str, object]) -> int:
        """Extract binary (0=Nonfall, 1=Fall) or 4-class action label."""
        if "label" in attrs:
            raw = int(attrs["label"])
            return (1 if raw != 0 else 0) if self.binary_labels else raw
        if "action" in attrs:
            raw = int(attrs["action"])
            return (1 if raw != 0 else 0) if self.binary_labels else raw

        parts = [p.lower() for p in h5_path.parts]
        for part in reversed(parts):
            if "falldetection" in part or "main_project" in part:
                continue
            if "nonfall" in part or "non_fall" in part:
                return 0
            if "fall" in part:
                return 1 if self.binary_labels else 3
            if not self.binary_labels:
                if "squat" in part:
                    return 2
                if "walk" in part:
                    return 1
            if "stand" in part or "sit" in part or "walk" in part or "squat" in part:
                return 0

        return 0

    def _process_h5_files(
        self,
        h5_files: list[Path],
        apply_filter: bool,
        filter_window: int,
        norm: str,
        layout: str,
        causal_filter: bool,
    ) -> None:
        for filepath in h5_files:
            amplitudes, attrs = load_csi_recording(filepath)
            label = self._extract_label(filepath, attrs)
            windows, _, _ = window_csi_amplitudes(
                amplitudes,
                window_size=self.window_size,
                stride=self.stride,
                apply_filter=apply_filter,
                filter_window=filter_window,
                norm=norm,
                layout=layout,
                causal_filter=causal_filter,
            )
            self.samples.extend(windows)
            self.labels.extend([label] * len(windows))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.samples[idx], self.labels[idx]