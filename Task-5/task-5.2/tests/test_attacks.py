import torch
from torch import nn

from adv_pipeline.attacks import fgsm, maximal_jsma, perturbation_norms, pgd_linf


class ChannelMeanClassifier(nn.Module):
    def forward(self, images):
        red = 10 * images[:, 0].mean(dim=(1, 2))
        blue = 10 * images[:, 2].mean(dim=(1, 2))
        return torch.stack((red, blue), dim=1)


def test_fgsm_and_pgd_obey_pixel_and_linf_bounds():
    model = ChannelMeanClassifier()
    images = torch.full((2, 3, 8, 8), 0.4)
    images[:, 0] = 0.6
    labels = torch.zeros(2, dtype=torch.long)
    for adversarial in (
        fgsm(model, images, labels, epsilon=0.2),
        pgd_linf(model, images, labels, epsilon=0.2, step_size=0.05, steps=5),
    ):
        assert adversarial.min() >= 0
        assert adversarial.max() <= 1
        assert (adversarial - images).abs().max() <= 0.200001
        assert not adversarial.requires_grad


def test_jsma_obeys_l0_budget_and_returns_metadata():
    model = ChannelMeanClassifier()
    images = torch.full((1, 3, 8, 8), 0.4)
    images[:, 0] = 0.6
    labels = torch.zeros(1, dtype=torch.long)
    result = maximal_jsma(
        model,
        images,
        labels,
        theta=0.1,
        max_l0_fraction=0.1,
        features_per_step=4,
        epsilon=0.2,
    )
    budget = int(images[0].numel() * 0.1)
    norms = perturbation_norms(images, result.images)
    assert result.modified_features.item() <= budget
    assert norms["l0"].item() <= budget
    assert norms["linf"].item() <= 0.200001
