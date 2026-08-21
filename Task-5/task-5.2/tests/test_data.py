import numpy as np
from PIL import Image

from adv_pipeline.data import build_transforms, stratified_split


def test_stratified_split_is_deterministic_disjoint_and_complete():
    targets = np.repeat(np.arange(4), 10)
    first = stratified_split(targets, 0.7, 0.15, seed=7)
    second = stratified_split(targets, 0.7, 0.15, seed=7)
    assert first == second
    sets = {name: set(indices) for name, indices in first.items()}
    assert not (sets["train"] & sets["val"])
    assert not (sets["train"] & sets["test"])
    assert not (sets["val"] & sets["test"])
    assert set.union(*sets.values()) == set(range(len(targets)))
    for indices in first.values():
        assert set(targets[indices]) == {0, 1, 2, 3}


def test_transforms_force_grayscale_images_to_three_channels():
    grayscale = Image.new("L", (40, 30), color=128)
    train_transform, eval_transform = build_transforms(32)
    assert train_transform(grayscale).shape == (3, 32, 32)
    assert eval_transform(grayscale).shape == (3, 32, 32)
