"""Vanilla-gradient saliency and Grad-CAM implementations."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def _normalise_map(values: torch.Tensor) -> torch.Tensor:
    flat = values.flatten(1)
    minimum = flat.min(dim=1).values[:, None, None]
    maximum = flat.max(dim=1).values[:, None, None]
    return (values - minimum) / (maximum - minimum + 1e-12)


def vanilla_saliency(
    model: nn.Module,
    images: torch.Tensor,
    targets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return max-channel absolute input gradients and the selected targets."""

    was_training = model.training
    model.eval()
    inputs = images.detach().clone().requires_grad_(True)
    logits = model(inputs)
    if targets is None:
        targets = logits.argmax(dim=1)
    selected = logits.gather(1, targets[:, None]).sum()
    gradients = torch.autograd.grad(selected, inputs, only_inputs=True)[0]
    saliency = gradients.abs().amax(dim=1)
    model.train(was_training)
    return _normalise_map(saliency).detach(), targets.detach()


class GradCAM:
    """Grad-CAM for an arbitrary spatial layer, managed as a context manager."""

    def __init__(self, model: nn.Module, layer: nn.Module):
        self.model = model
        self.activation: torch.Tensor | None = None
        self.handle = layer.register_forward_hook(self._capture_activation)

    def _capture_activation(
        self, _module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> None:
        self.activation = output

    def generate(
        self, images: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        was_training = self.model.training
        self.model.eval()
        logits = self.model(images)
        if targets is None:
            targets = logits.argmax(dim=1)
        if self.activation is None or self.activation.ndim != 4:
            raise RuntimeError("The selected Grad-CAM layer did not produce a spatial tensor")
        scores = logits.gather(1, targets[:, None]).sum()
        gradients = torch.autograd.grad(scores, self.activation, only_inputs=True)[0]
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activation).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, images.shape[-2:], mode="bilinear", align_corners=False)
        self.model.train(was_training)
        return _normalise_map(cam[:, 0]).detach(), targets.detach()

    def close(self) -> None:
        self.handle.remove()

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()
