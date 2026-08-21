"""Caltech-101 loading, deterministic stratified splitting, and transforms."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

from .config import ExperimentConfig


class ConvertRGB:
    """Convert grayscale/RGBA PIL images to a consistent three-channel format."""

    def __call__(self, image):
        return image.convert("RGB")


class TransformedSubset(Dataset):
    """A subset with its own transform, avoiding shared-dataset transform bugs."""

    def __init__(self, dataset: Dataset, indices: list[int], transform: Callable):
        self.dataset = dataset
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image, label = self.dataset[self.indices[index]]
        return self.transform(image), int(label)


@dataclass
class DataBundle:
    train: Dataset
    val: Dataset
    test: Dataset
    class_names: list[str]
    split_indices: dict[str, list[int]]

    @property
    def num_classes(self) -> int:
        return len(self.class_names)


def stratified_split(
    targets: list[int] | np.ndarray,
    train_fraction: float,
    val_fraction: float,
    seed: int,
) -> dict[str, list[int]]:
    """Split every class independently so all Caltech categories are represented."""

    labels = np.asarray(targets, dtype=np.int64)
    rng = np.random.default_rng(seed)
    result: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        n = len(indices)
        n_train = max(1, int(round(n * train_fraction)))
        n_val = max(1, int(round(n * val_fraction)))
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1
        result["train"].extend(indices[:n_train].tolist())
        result["val"].extend(indices[n_train : n_train + n_val].tolist())
        result["test"].extend(indices[n_train + n_val :].tolist())
    for values in result.values():
        rng.shuffle(values)
    return result


def build_transforms(image_size: int) -> tuple[Callable, Callable]:
    """Return train/evaluation transforms without normalization.

    Normalization lives in the model wrapper so attacks operate in true pixel
    space.  RandomResizedCrop and flipping are restricted to training.
    """

    train_transform = transforms.Compose(
        [
            ConvertRGB(),
            transforms.RandomResizedCrop(
                image_size, scale=(0.75, 1.0), interpolation=InterpolationMode.BILINEAR
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
        ]
    )
    eval_transform = transforms.Compose(
        [
            ConvertRGB(),
            transforms.Resize(
                int(image_size * 256 / 224), interpolation=InterpolationMode.BILINEAR
            ),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
        ]
    )
    return train_transform, eval_transform


def _load_or_create_splits(
    targets: list[int], config: ExperimentConfig, split_file: Path
) -> dict[str, list[int]]:
    if split_file.exists():
        payload = json.loads(split_file.read_text(encoding="utf-8"))
        if (
            payload.get("seed") == config.seed
            and payload.get("dataset_size") == len(targets)
            and payload.get("train_fraction") == config.train_fraction
            and payload.get("val_fraction") == config.val_fraction
        ):
            return payload["indices"]
    indices = stratified_split(
        targets, config.train_fraction, config.val_fraction, config.seed
    )
    split_file.parent.mkdir(parents=True, exist_ok=True)
    split_file.write_text(
        json.dumps(
            {
                "seed": config.seed,
                "dataset_size": len(targets),
                "train_fraction": config.train_fraction,
                "val_fraction": config.val_fraction,
                "indices": indices,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return indices


def build_datasets(config: ExperimentConfig) -> DataBundle:
    train_transform, eval_transform = build_transforms(config.image_size)
    if config.dataset == "fake":
        base = datasets.FakeData(
            size=config.fake_size,
            image_size=(3, config.image_size, config.image_size),
            num_classes=10,
            transform=None,
            random_offset=config.seed,
        )
        targets = [base[i][1] for i in range(len(base))]
        class_names = [f"class_{i}" for i in range(10)]
        split_file = config.output_path / "splits_fake.json"
    else:
        base = datasets.Caltech101(
            root=config.data_dir,
            target_type="category",
            download=config.download,
            transform=None,
        )
        targets = [int(value) for value in base.y]
        class_names = list(base.categories)
        split_file = config.output_path / "splits_caltech101.json"

    split_indices = _load_or_create_splits(targets, config, split_file)
    return DataBundle(
        train=TransformedSubset(base, split_indices["train"], train_transform),
        val=TransformedSubset(base, split_indices["val"], eval_transform),
        test=TransformedSubset(base, split_indices["test"], eval_transform),
        class_names=class_names,
        split_indices=split_indices,
    )


def build_loaders(
    bundle: DataBundle, config: ExperimentConfig
) -> dict[str, DataLoader]:
    generator = torch.Generator().manual_seed(config.seed)
    common = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": config.num_workers > 0,
    }
    return {
        "train": DataLoader(bundle.train, shuffle=True, generator=generator, **common),
        "val": DataLoader(bundle.val, shuffle=False, **common),
        "test": DataLoader(bundle.test, shuffle=False, **common),
    }
