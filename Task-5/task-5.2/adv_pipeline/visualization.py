"""Publication-ready plots for training, attacks, and forensic case studies."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from .attacks import fgsm, pgd_linf
from .explainability import GradCAM, vanilla_saliency


def _ensure_parent(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _image(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy()


def plot_training_history(history: list[dict[str, float]], path: str | Path) -> None:
    path = _ensure_parent(path)
    epochs = [int(row["epoch"]) for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="validation")
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy", title="Loss")
    axes[1].plot(epochs, [row["train_accuracy"] for row in history], label="train")
    axes[1].plot(epochs, [row["val_accuracy"] for row in history], label="validation")
    axes[1].set(xlabel="Epoch", ylabel="Accuracy", title="Accuracy", ylim=(0, 1))
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_attack_sweep(rows: list[dict[str, Any]], path: str | Path, title: str) -> None:
    path = _ensure_parent(path)
    figure, axis = plt.subplots(figsize=(7, 4.5))
    attacks = sorted({str(row["attack"]) for row in rows})
    for attack in attacks:
        selected = sorted(
            (row for row in rows if row["attack"] == attack), key=lambda row: row["epsilon"]
        )
        axis.plot(
            [255 * float(row["epsilon"]) for row in selected],
            [float(row["attacked_accuracy"]) for row in selected],
            marker="o",
            label=attack.upper(),
        )
    axis.set(
        xlabel="Perturbation budget epsilon (pixel levels / 255)",
        ylabel="Test accuracy",
        title=title,
        ylim=(0, 1),
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def find_successful_attack(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    epsilon: float,
    attack: str = "pgd",
    pgd_steps: int = 10,
    pgd_step_size: float = 2 / 255,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Find a naturally correct sample which the requested attack flips."""

    model.eval()
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.no_grad():
            clean_correct = model(images).argmax(1).eq(labels)
        if attack == "pgd":
            adversarial = pgd_linf(
                model, images, labels, epsilon, pgd_step_size, pgd_steps
            )
        elif attack == "fgsm":
            adversarial = fgsm(model, images, labels, epsilon)
        else:
            raise ValueError("Forensic plots currently support fgsm or pgd")
        with torch.no_grad():
            flipped = model(adversarial).argmax(1).ne(labels)
        candidates = torch.nonzero(clean_correct & flipped, as_tuple=False).flatten()
        if len(candidates):
            index = int(candidates[0])
            return images[index : index + 1], labels[index : index + 1], adversarial[index : index + 1]
    raise RuntimeError("No correctly classified sample was flipped at the requested epsilon")


def forensic_figure(
    model: nn.Module,
    gradcam_layer: nn.Module,
    clean: torch.Tensor,
    adversarial: torch.Tensor,
    truth: torch.Tensor,
    class_names: list[str],
    path: str | Path,
    title: str,
) -> None:
    """Compare input, perturbation, saliency, and Grad-CAM before/after attack."""

    path = _ensure_parent(path)
    with torch.no_grad():
        clean_logits = model(clean)
        adversarial_logits = model(adversarial)
        clean_prediction = int(clean_logits.argmax(1)[0])
        adversarial_prediction = int(adversarial_logits.argmax(1)[0])
        clean_confidence = float(clean_logits.softmax(1).max(1).values[0])
        adversarial_confidence = float(adversarial_logits.softmax(1).max(1).values[0])
    clean_saliency, _ = vanilla_saliency(model, clean)
    adversarial_saliency, _ = vanilla_saliency(model, adversarial)
    with GradCAM(model, gradcam_layer) as gradcam:
        clean_cam, _ = gradcam.generate(clean)
        adversarial_cam, _ = gradcam.generate(adversarial)

    difference = (adversarial - clean)[0].detach().cpu()
    difference_display = difference.abs().amax(0)
    figure, axes = plt.subplots(2, 4, figsize=(15, 7))
    axes[0, 0].imshow(_image(clean[0]))
    axes[0, 0].set_title(
        f"Clean: {class_names[clean_prediction]}\nconfidence={clean_confidence:.3f}"
    )
    axes[1, 0].imshow(_image(adversarial[0]))
    axes[1, 0].set_title(
        f"Attacked: {class_names[adversarial_prediction]}\nconfidence={adversarial_confidence:.3f}"
    )
    axes[0, 1].imshow(np.zeros_like(difference_display), cmap="magma", vmin=0, vmax=1)
    axes[0, 1].set_title("No perturbation")
    axes[1, 1].imshow(difference_display, cmap="magma")
    axes[1, 1].set_title(
        f"|noise| (amplified)\nL-inf={difference.abs().max().item():.5f}"
    )
    for row, (saliency, cam, image) in enumerate(
        ((clean_saliency, clean_cam, clean), (adversarial_saliency, adversarial_cam, adversarial))
    ):
        axes[row, 2].imshow(_image(image[0]))
        axes[row, 2].imshow(saliency[0].cpu(), cmap="hot", alpha=0.55)
        axes[row, 2].set_title("Vanilla saliency")
        axes[row, 3].imshow(_image(image[0]))
        axes[row, 3].imshow(cam[0].cpu(), cmap="jet", alpha=0.45)
        axes[row, 3].set_title("Grad-CAM")
    for axis in axes.flat:
        axis.axis("off")
    true_name = class_names[int(truth[0])]
    figure.suptitle(f"{title}\nGround truth: {true_name}", fontsize=14)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def defense_comparison_figure(
    baseline: nn.Module,
    hardened: nn.Module,
    baseline_layer: nn.Module,
    hardened_layer: nn.Module,
    clean: torch.Tensor,
    adversarial: torch.Tensor,
    truth: torch.Tensor,
    class_names: list[str],
    path: str | Path,
    title: str,
) -> None:
    """Compare both XAI methods on the exact same baseline-crafted attack."""

    path = _ensure_parent(path)
    figure, axes = plt.subplots(2, 4, figsize=(15, 7))
    for row, (name, model, layer) in enumerate(
        (("Original", baseline, baseline_layer), ("Hardened", hardened, hardened_layer))
    ):
        with torch.no_grad():
            clean_pred = int(model(clean).argmax(1)[0])
            attack_pred = int(model(adversarial).argmax(1)[0])
        attack_saliency, _ = vanilla_saliency(model, adversarial)
        with GradCAM(model, layer) as gradcam:
            clean_cam, _ = gradcam.generate(clean)
            attack_cam, _ = gradcam.generate(adversarial)
        axes[row, 0].imshow(_image(clean[0]))
        axes[row, 0].set_title(f"{name} clean\n{class_names[clean_pred]}")
        axes[row, 1].imshow(_image(clean[0]))
        axes[row, 1].imshow(clean_cam[0].cpu(), cmap="jet", alpha=0.45)
        axes[row, 1].set_title("Clean Grad-CAM")
        axes[row, 2].imshow(_image(adversarial[0]))
        axes[row, 2].imshow(attack_saliency[0].cpu(), cmap="hot", alpha=0.55)
        axes[row, 2].set_title(f"Attack saliency\n{class_names[attack_pred]}")
        axes[row, 3].imshow(_image(adversarial[0]))
        axes[row, 3].imshow(attack_cam[0].cpu(), cmap="jet", alpha=0.45)
        axes[row, 3].set_title("Attack Grad-CAM")
    for axis in axes.flat:
        axis.axis("off")
    figure.suptitle(
        f"{title}\nSame adversarial tensor; ground truth: {class_names[int(truth[0])]}",
        fontsize=14,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
