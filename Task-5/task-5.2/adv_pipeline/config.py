"""Configuration and reproducibility helpers."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch


@dataclass
class ExperimentConfig:
    """All settings needed to reproduce an experiment.

    Epsilon values are in unnormalised image space, where one intensity level in
    an 8-bit image is 1/255.
    """

    data_dir: str = "data"
    output_dir: str = "artifacts"
    architectures: list[str] = field(
        default_factory=lambda: ["resnet34", "mobilenet_v2"]
    )
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 2
    seed: int = 42
    train_fraction: float = 0.70
    val_fraction: float = 0.15
    baseline_epochs: int = 12
    defense_epochs: int = 8
    patience: int = 4
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    epsilon_values: list[float] = field(
        default_factory=lambda: [1 / 255, 2 / 255, 4 / 255, 8 / 255, 12 / 255]
    )
    pgd_steps: int = 10
    pgd_step_size: float = 2 / 255
    defense_epsilon: float = 8 / 255
    adversarial_fraction: float = 0.5
    max_eval_batches: int | None = None
    download: bool = True
    pretrained: bool = True
    dataset: str = "caltech101"
    fake_size: int = 96

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir)

    def validate(self) -> None:
        if self.dataset not in {"caltech101", "fake"}:
            raise ValueError("dataset must be 'caltech101' or 'fake'")
        if not 0 < self.train_fraction < 1:
            raise ValueError("train_fraction must be in (0, 1)")
        if not 0 < self.val_fraction < 1 - self.train_fraction:
            raise ValueError("val_fraction leaves no test split")
        if not 0 <= self.adversarial_fraction <= 1:
            raise ValueError("adversarial_fraction must be in [0, 1]")
        if any(not 0 <= eps <= 1 for eps in self.epsilon_values):
            raise ValueError("epsilon values must be in [0, 1]")

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch without assuming a CUDA device."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False")
    return torch.device(requested)
