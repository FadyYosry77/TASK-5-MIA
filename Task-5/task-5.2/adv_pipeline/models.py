"""Transfer-learning models with pixel-space normalization wrappers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torchvision import models

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class NormalizedModel(nn.Module):
    """Normalize `[0,1]` tensors immediately before the ImageNet backbone."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.backbone((images - self.mean) / self.std)


def build_model(
    architecture: str, num_classes: int, pretrained: bool = True
) -> NormalizedModel:
    """Build a model and unfreeze only its last convolutional block and head."""

    if architecture == "resnet34":
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        backbone = models.resnet34(weights=weights)
        backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
        for parameter in backbone.parameters():
            parameter.requires_grad = False
        for parameter in backbone.layer4[-1].parameters():
            parameter.requires_grad = True
        for parameter in backbone.fc.parameters():
            parameter.requires_grad = True
    elif architecture == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        backbone = models.mobilenet_v2(weights=weights)
        backbone.classifier[1] = nn.Linear(backbone.classifier[1].in_features, num_classes)
        for parameter in backbone.parameters():
            parameter.requires_grad = False
        for parameter in backbone.features[-1].parameters():
            parameter.requires_grad = True
        for parameter in backbone.classifier.parameters():
            parameter.requires_grad = True
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")
    return NormalizedModel(backbone)


def target_layer(model: NormalizedModel, architecture: str) -> nn.Module:
    """Return the final spatial convolutional block used by Grad-CAM."""

    if architecture == "resnet34":
        return model.backbone.layer4[-1]
    if architecture == "mobilenet_v2":
        return model.backbone.features[-1]
    raise ValueError(f"Unsupported architecture: {architecture}")


def trainable_parameter_summary(model: nn.Module) -> dict[str, int | float]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return {
        "total": total,
        "trainable": trainable,
        "trainable_fraction": trainable / total,
    }


def save_checkpoint(
    path: str | Path,
    model: NormalizedModel,
    architecture: str,
    num_classes: int,
    class_names: list[str],
    extra: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "architecture": architecture,
            "num_classes": num_classes,
            "class_names": class_names,
            "extra": extra or {},
        },
        path,
    )


def load_checkpoint(
    path: str | Path, device: torch.device
) -> tuple[NormalizedModel, dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=True)
    model = build_model(
        payload["architecture"], payload["num_classes"], pretrained=False
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    return model, payload
