from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def _run_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """Run one training (when optimizer is provided) or evaluation epoch."""
    is_training = optimizer is not None
    model.train(is_training)
    running_loss = 0.0
    correct_preds = 0
    total_samples = 0

    with torch.set_grad_enabled(is_training):
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)

            if is_training:
                optimizer.zero_grad()

            logits = model(x)
            loss = criterion(logits, y)

            if is_training:
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * x.size(0)
            preds = torch.argmax(logits, dim=1)
            correct_preds += (preds == y).sum().item()
            total_samples += x.size(0)

    epoch_loss = running_loss / total_samples
    epoch_acc = correct_preds / total_samples
    return epoch_loss, epoch_acc


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Runs one training epoch over the dataset."""
    return _run_epoch(model, dataloader, criterion, device, optimizer=optimizer)


def validate_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluates model performance on the validation set."""
    return _run_epoch(model, dataloader, criterion, device)


def _compute_class_weights(
    train_loader: DataLoader, device: torch.device
) -> torch.Tensor | None:
    """Compute balanced inverse-frequency weights if dataset exposes .labels."""
    dataset = train_loader.dataset
    if not hasattr(dataset, "labels"):
        return None
    labels_tensor = torch.as_tensor(dataset.labels, dtype=torch.long)
    if labels_tensor.numel() == 0:
        return None
    class_counts = torch.bincount(labels_tensor)
    if (class_counts == 0).any():
        return None
    weights = class_counts.sum().float() / (len(class_counts) * class_counts.float())
    return weights.to(device)


def run_training(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 5,
    lr: float = 1e-4,
    weight_decay: float = 1e-2,
    save_path: str = "checkpoints/best_model.pth",
    device: torch.device = None,
    model_config: dict[str, object] | None = None,
) -> None:
    """Executes training with class-balanced loss, Cosine Annealing, and best-loss checkpointing."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    class_weights = _compute_class_weights(train_loader, device)
    if class_weights is not None:
        print(f"Using balanced class weights: {class_weights.tolist()}")
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    print(f"Starting training on device: {device}")
    print("-" * 65)

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = validate_one_epoch(
            model, val_loader, criterion, device
        )

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] | "
            f"Train Loss: {train_loss:.4f} - Train Acc: {train_acc*100:.2f}% | "
            f"Val Loss: {val_loss:.4f} - Val Acc: {val_acc*100:.2f}% | "
            f"LR: {current_lr:.6f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            payload: object = (
                {"model_state_dict": model.state_dict(), "config": model_config}
                if model_config is not None
                else model.state_dict()
            )
            torch.save(payload, save_path)
            print(f"  --> Saved new best checkpoint to '{save_path}'")

    print("-" * 65)
    print("Training process finished.")