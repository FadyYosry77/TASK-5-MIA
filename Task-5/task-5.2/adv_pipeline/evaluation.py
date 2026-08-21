"""Clean, adversarial, per-class, and perturbation evaluation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from .attacks import fgsm, maximal_jsma, perturbation_norms, pgd_linf


@torch.no_grad()
def evaluate_clean(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    max_batches: int | None = None,
) -> dict[str, Any]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    top5_correct = 0
    count = 0
    class_correct = np.zeros(num_classes, dtype=np.int64)
    class_count = np.zeros(num_classes, dtype=np.int64)
    for batch_index, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()
        predictions = logits.argmax(dim=1)
        correct_mask = predictions.eq(labels)
        correct += correct_mask.sum().item()
        k = min(5, num_classes)
        top5_correct += logits.topk(k, dim=1).indices.eq(labels[:, None]).any(dim=1).sum().item()
        count += len(labels)
        for label, is_correct in zip(labels.cpu().tolist(), correct_mask.cpu().tolist()):
            class_count[label] += 1
            class_correct[label] += int(is_correct)
    per_class = np.divide(
        class_correct,
        class_count,
        out=np.zeros_like(class_correct, dtype=float),
        where=class_count != 0,
    )
    return {
        "samples": count,
        "loss": loss_sum / max(count, 1),
        "accuracy": correct / max(count, 1),
        "top5_accuracy": top5_correct / max(count, 1),
        "macro_accuracy": float(per_class[class_count > 0].mean()),
        "per_class_accuracy": per_class.tolist(),
    }


def _make_attack(
    name: str,
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
    pgd_steps: int,
    pgd_step_size: float,
) -> torch.Tensor:
    if name == "fgsm":
        return fgsm(model, images, labels, epsilon)
    if name == "pgd":
        return pgd_linf(model, images, labels, epsilon, pgd_step_size, pgd_steps)
    if name == "jsma":
        return maximal_jsma(model, images, labels, epsilon=epsilon).images
    raise ValueError(f"Unknown attack: {name}")


def evaluate_attack(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    attack: str,
    epsilon: float,
    pgd_steps: int = 10,
    pgd_step_size: float = 2 / 255,
    max_batches: int | None = None,
) -> dict[str, float | int]:
    """Evaluate accuracy and success rate, conditioning ASR on clean correctness."""

    model.eval()
    total = clean_correct = attacked_correct = successful = 0
    norm_values: dict[str, list[torch.Tensor]] = {"l0": [], "l2": [], "linf": []}
    for batch_index, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images, labels = images.to(device), labels.to(device)
        with torch.no_grad():
            clean_predictions = model(images).argmax(dim=1)
        adversarial = _make_attack(
            attack, model, images, labels, epsilon, pgd_steps, pgd_step_size
        )
        with torch.no_grad():
            attacked_predictions = model(adversarial).argmax(dim=1)
        initially_correct = clean_predictions.eq(labels)
        success_mask = initially_correct & attacked_predictions.ne(labels)
        total += len(labels)
        clean_correct += initially_correct.sum().item()
        attacked_correct += attacked_predictions.eq(labels).sum().item()
        successful += success_mask.sum().item()
        for key, values in perturbation_norms(images, adversarial).items():
            norm_values[key].append(values.cpu())
    means = {
        key: torch.cat(values).mean().item() if values else 0.0
        for key, values in norm_values.items()
    }
    return {
        "samples": total,
        "epsilon": epsilon,
        "clean_accuracy": clean_correct / max(total, 1),
        "attacked_accuracy": attacked_correct / max(total, 1),
        "attack_success_rate": successful / max(clean_correct, 1),
        "successful_attacks": successful,
        "initially_correct": clean_correct,
        "mean_l0": means["l0"],
        "mean_l2": means["l2"],
        "mean_linf": means["linf"],
    }


def epsilon_sweep(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    attacks: list[str],
    epsilon_values: list[float],
    pgd_steps: int,
    pgd_step_size: float,
    max_batches: int | None = None,
) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for attack in attacks:
        for epsilon in epsilon_values:
            metrics = evaluate_attack(
                model,
                loader,
                device,
                attack,
                epsilon,
                pgd_steps,
                pgd_step_size,
                max_batches,
            )
            rows.append({"attack": attack, **metrics})
            print(
                f"attack={attack} eps={epsilon:.5f} "
                f"acc={metrics['attacked_accuracy']:.4f} "
                f"asr={metrics['attack_success_rate']:.4f}"
            )
    return rows
