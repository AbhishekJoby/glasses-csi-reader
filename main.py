import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from datasets.csi_dataset import H5CSIDataset, load_split_recordings
from models.ted_bilstm_transformer import TedNetBiLSTMTransformer
from preprocessing import (
    amplitude_to_decibels,
    apply_median_filter,
    find_recording,
    load_csi_amplitudes,
    select_subcarrier_trace,
)
from training.trainer import run_training
from preprocessing.plotting import plot_filter_comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TED-Net CSI Hybrid Fall Detection Pipeline"
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=["preview", "train"],
        default="preview",
        help="Execution mode: 'preview' (plot filter) or 'train' (train hybrid model)",
    )

    # Dataset arguments
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("FallDetection_DATA"),
        help="Dataset directory containing .h5 files",
    )
    parser.add_argument(
        "--device-filter",
        type=str,
        choices=["ESP32", "HP", "all"],
        default="ESP32",
        help="Restrict training recordings by hardware device (default: ESP32)",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Optional cap on number of recordings for quick smoke runs",
    )
    parser.add_argument(
        "--file", type=Path, help="Specific HDF5 recording for preview mode"
    )
    parser.add_argument(
        "--output-image",
        type=Path,
        default=Path("median_filter_preview.png"),
        help="Output chart path for preview mode (default: median_filter_preview.png)",
    )
    parser.add_argument(
        "--filter-window",
        type=int,
        default=5,
        help="Median filter window size (default: 5)",
    )
    parser.add_argument(
        "--subcarrier",
        type=int,
        default=0,
        help="Subcarrier index for preview plotting",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=30,
        help="Number of CSI temporal frames per window tensor (default: 30)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=5,
        help="Sliding window stride step size (default: 5)",
    )
    parser.add_argument(
        "--norm",
        type=str,
        choices=["zscore", "legacy", "none"],
        default="zscore",
        help="Normalization method (default: zscore)",
    )
    parser.add_argument(
        "--layout",
        type=str,
        choices=["cst", "legacy"],
        default="cst",
        help="Tensor axis layout: 'cst'=(Antennas, Subcarriers, Time) or 'legacy'",
    )

    # Training arguments
    parser.add_argument(
        "--epochs", type=int, default=50, help="Number of training epochs (default: 50)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for model training (default: 32)",
    )
    parser.add_argument(
        "--lr", type=float, default=1e-4, help="Learning rate for AdamW (default: 1e-4)"
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-2,
        help="L2 weight decay penalty (default: 1e-2)",
    )
    parser.add_argument(
        "--classes",
        type=int,
        choices=[2, 4],
        default=2,
        help="Number of target classes: 2 [Nonfall, Fall] or 4 (default: 2)",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default="checkpoints/esp32_fall_model.pth",
        help="Path to save the best model checkpoint",
    )

    args = parser.parse_args()
    if args.filter_window < 1 or args.filter_window % 2 == 0:
        parser.error("--filter-window must be a positive odd integer")
    if args.subcarrier < 0:
        parser.error("--subcarrier must be zero or greater")
    return args


def run_preview_pipeline(args: argparse.Namespace) -> None:
    """Load one recording, apply median filtering, and save a before/after dB comparison plot."""
    source = find_recording(args.input_dir, args.file)
    amplitudes = load_csi_amplitudes(source)
    filtered = apply_median_filter(amplitudes, args.filter_window, time_axis=1)

    before_db = amplitude_to_decibels(select_subcarrier_trace(amplitudes, args.subcarrier))
    after_db = amplitude_to_decibels(select_subcarrier_trace(filtered, args.subcarrier))

    output_image = args.output_image.resolve()
    plot_filter_comparison(
        before_db,
        after_db,
        output_image,
        source.name,
        args.subcarrier,
        args.filter_window,
    )
    print(f"Recording: {source}")
    print(f"Chart: {output_image}")


def run_training_pipeline(args: argparse.Namespace) -> None:
    """Load recording-level splits and train TedNetBiLSTMTransformer."""
    train_files, val_files = load_split_recordings(
        args.input_dir,
        device_filter=args.device_filter,
        max_files=args.max_files,
    )
    print(
        f"Resolved {len(train_files)} train and {len(val_files)} val recordings "
        f"(device_filter={args.device_filter})."
    )

    binary_labels = args.classes == 2
    common_ds_kwargs = {
        "window_size": args.window_size,
        "stride": args.stride,
        "apply_filter": True,
        "filter_window": args.filter_window,
        "norm": args.norm,
        "layout": args.layout,
        "causal_filter": True,
        "binary_labels": binary_labels,
    }
    train_dataset = H5CSIDataset(h5_files=train_files, **common_ds_kwargs)
    val_dataset = H5CSIDataset(h5_files=val_files, **common_ds_kwargs)

    sample_tensor, _ = train_dataset[0]
    in_channels, subcarriers, _ = sample_tensor.shape

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False
    )

    print(
        f"Windows ready: {len(train_dataset)} train, {len(val_dataset)} val | "
        f"tensor shape: {tuple(sample_tensor.shape)}"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TedNetBiLSTMTransformer(
        in_channels=in_channels,
        cnn_feature_dim=384,
        lstm_hidden_dim=192,
        num_lstm_layers=2,
        nhead=8,
        num_transformer_layers=2,
        num_classes=args.classes,
        dropout=0.3,
    )

    model_config = {
        "in_channels": in_channels,
        "subcarriers": subcarriers,
        "num_classes": args.classes,
        "fall_class_idx": 1 if binary_labels else 3,
        "window_size": args.window_size,
        "stride": args.stride,
        "filter_window": args.filter_window,
        "norm": args.norm,
        "layout": args.layout,
        "device_filter": args.device_filter,
    }

    run_training(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        save_path=args.save_path,
        device=device,
        model_config=model_config,
    )


def main() -> None:
    args = parse_args()
    if args.mode == "preview":
        run_preview_pipeline(args)
    elif args.mode == "train":
        run_training_pipeline(args)


if __name__ == "__main__":
    main()