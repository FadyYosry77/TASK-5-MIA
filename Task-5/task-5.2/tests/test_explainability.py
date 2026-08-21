import torch
from torch import nn

from adv_pipeline.explainability import GradCAM, vanilla_saliency


class TinyConvNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU())
        self.head = nn.Linear(4, 3)

    def forward(self, images):
        features = self.features(images)
        return self.head(features.mean(dim=(2, 3)))


def test_saliency_and_gradcam_are_normalised_and_image_sized():
    model = TinyConvNet()
    images = torch.rand(2, 3, 12, 10)
    saliency, targets = vanilla_saliency(model, images)
    with GradCAM(model, model.features[0]) as gradcam:
        cam, cam_targets = gradcam.generate(images, targets)
    for values in (saliency, cam):
        assert values.shape == (2, 12, 10)
        assert values.min() >= 0
        assert values.max() <= 1
    assert torch.equal(targets, cam_targets)
