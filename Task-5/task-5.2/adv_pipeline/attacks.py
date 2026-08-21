"""White-box adversarial attacks operating on unnormalised `[0,1]` images."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


def _validate_images(images: torch.Tensor, epsilon: float) -> None:
    if images.ndim != 4:
        raise ValueError("images must have shape [N, C, H, W]")
    if not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be in [0, 1]")


def fgsm(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """Untargeted Fast Gradient Sign Method (Goodfellow et al., 2015)."""

    _validate_images(images, epsilon)
    was_training = model.training
    model.eval()
    inputs = images.detach().clone().requires_grad_(True)
    loss = F.cross_entropy(model(inputs), labels)
    gradient = torch.autograd.grad(loss, inputs, only_inputs=True)[0]
    adversarial = (inputs + epsilon * gradient.sign()).clamp(0.0, 1.0).detach()
    model.train(was_training)
    return adversarial


def pgd_linf(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
    step_size: float = 2 / 255,
    steps: int = 10,
    random_start: bool = True,
) -> torch.Tensor:
    """Untargeted projected-gradient attack constrained by L-infinity epsilon."""

    _validate_images(images, epsilon)
    if steps < 1 or step_size <= 0:
        raise ValueError("steps and step_size must be positive")
    was_training = model.training
    model.eval()
    clean = images.detach()
    if random_start and epsilon > 0:
        adversarial = clean + torch.empty_like(clean).uniform_(-epsilon, epsilon)
        adversarial = adversarial.clamp(0.0, 1.0)
    else:
        adversarial = clean.clone()
    for _ in range(steps):
        adversarial.requires_grad_(True)
        loss = F.cross_entropy(model(adversarial), labels)
        gradient = torch.autograd.grad(loss, adversarial, only_inputs=True)[0]
        adversarial = adversarial.detach() + step_size * gradient.sign()
        delta = (adversarial - clean).clamp(-epsilon, epsilon)
        adversarial = (clean + delta).clamp(0.0, 1.0).detach()
    model.train(was_training)
    return adversarial


@dataclass
class JSMAResult:
    images: torch.Tensor
    modified_features: torch.Tensor
    success: torch.Tensor


def maximal_jsma(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    theta: float = 0.1,
    max_l0_fraction: float = 0.01,
    features_per_step: int = 16,
    epsilon: float = 1.0,
) -> JSMAResult:
    """Efficient untargeted maximal saliency-map attack.

    At each iteration, this implementation changes the unmodified scalar input
    features with the greatest absolute derivative of the true-class
    probability, choosing the direction that decreases that probability.  It is
    the maximal-direction, non-targeted JSMA idea from Wiyatno & Xu (2018), with
    top-k selection instead of the original O(d^2) pixel-pair search.  The
    approximation is necessary for 224x224 colour images and is explicitly
    reported as such in the project report.
    """

    _validate_images(images, epsilon)
    if theta <= 0 or not 0 < max_l0_fraction <= 1 or features_per_step < 1:
        raise ValueError("theta, max_l0_fraction, and features_per_step must be positive")
    was_training = model.training
    model.eval()
    clean = images.detach()
    adversarial = clean.clone()
    batch_size = len(images)
    flat_features = images[0].numel()
    budget = max(1, int(flat_features * max_l0_fraction))
    modified = torch.zeros(
        (batch_size, flat_features), dtype=torch.bool, device=images.device
    )

    while int(modified.sum(dim=1).max().item()) < budget:
        with torch.no_grad():
            active = model(adversarial).argmax(dim=1).eq(labels)
        if not active.any():
            break
        variable = adversarial.detach().requires_grad_(True)
        probabilities = model(variable).softmax(dim=1)
        true_probability = probabilities.gather(1, labels[:, None]).sum()
        gradient = torch.autograd.grad(true_probability, variable, only_inputs=True)[0]
        flat_gradient = gradient.flatten(1)
        scores = flat_gradient.abs().masked_fill(modified, -1.0)
        scores[~active] = -1.0
        remaining = budget - modified.sum(dim=1)
        k = min(features_per_step, int(remaining[active].min().item()))
        if k <= 0:
            break
        selected = scores.topk(k, dim=1).indices
        valid = active[:, None].expand_as(selected)
        changes = torch.zeros_like(flat_gradient)
        direction = -flat_gradient.gather(1, selected).sign() * theta
        changes.scatter_(1, selected, direction * valid)
        modified.scatter_(1, selected, valid)
        candidate = adversarial.flatten(1) + changes
        candidate = candidate.view_as(adversarial)
        delta = (candidate - clean).clamp(-epsilon, epsilon)
        adversarial = (clean + delta).clamp(0.0, 1.0).detach()

    with torch.no_grad():
        success = model(adversarial).argmax(dim=1).ne(labels)
    model.train(was_training)
    return JSMAResult(adversarial, modified.sum(dim=1), success)


def perturbation_norms(clean: torch.Tensor, adversarial: torch.Tensor) -> dict[str, torch.Tensor]:
    delta = (adversarial - clean).flatten(1)
    return {
        "l0": delta.ne(0).sum(dim=1).float(),
        "l2": delta.norm(p=2, dim=1),
        "linf": delta.abs().max(dim=1).values,
    }
