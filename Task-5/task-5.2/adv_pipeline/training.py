"""Baseline fine-tuning and FGSM adversarial training."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from .attacks import fgsm


@dataclass
class FitResult:
    history: list[dict[str, float]]
    best_state: dict[str, torch.Tensor]
    best_val_accuracy: float


def _run_clean_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    correct = 0
    count = 0
    context = torch.enable_grad if training else torch.no_grad
    with context():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(labels)
            correct += logits.argmax(dim=1).eq(labels).sum().item()
            count += len(labels)
    return loss_sum / max(count, 1), correct / max(count, 1)


def _run_adversarial_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    epsilon: float,
    adversarial_fraction: float,
) -> tuple[float, float]:
    model.train()
    loss_sum = 0.0
    correct = 0
    count = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        n_adversarial = min(len(images), max(0, round(len(images) * adversarial_fraction)))
        if n_adversarial:
            attacked = fgsm(model, images[:n_adversarial], labels[:n_adversarial], epsilon)
            mixed_images = torch.cat((images, attacked), dim=0)
            mixed_labels = torch.cat((labels, labels[:n_adversarial]), dim=0)
        else:
            mixed_images, mixed_labels = images, labels
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(mixed_images)
        loss = F.cross_entropy(logits, mixed_labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(mixed_labels)
        correct += logits.argmax(dim=1).eq(mixed_labels).sum().item()
        count += len(mixed_labels)
    return loss_sum / max(count, 1), correct / max(count, 1)


def fit_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    patience: int,
    adversarial_epsilon: float | None = None,
    adversarial_fraction: float = 0.5,
) -> FitResult:
    """Fine-tune with early stopping; optionally mix FGSM samples each batch."""

    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters, lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.3, patience=max(1, patience // 2)
    )
    history: list[dict[str, float]] = []
    best_accuracy = -1.0
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        if adversarial_epsilon is None:
            train_loss, train_accuracy = _run_clean_epoch(
                model, train_loader, device, optimizer
            )
        else:
            train_loss, train_accuracy = _run_adversarial_epoch(
                model,
                train_loader,
                device,
                optimizer,
                adversarial_epsilon,
                adversarial_fraction,
            )
        val_loss, val_accuracy = _run_clean_epoch(model, val_loader, device, None)
        scheduler.step(val_accuracy)
        row = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "seconds": time.perf_counter() - start,
        }
        history.append(row)
        print(
            f"epoch={epoch:02d} train_acc={train_accuracy:.4f} "
            f"val_acc={val_accuracy:.4f} val_loss={val_loss:.4f}"
        )
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break
    model.load_state_dict(best_state)
    return FitResult(history, best_state, best_accuracy)
