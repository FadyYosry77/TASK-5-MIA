import torch

from adv_pipeline.models import build_model, target_layer, trainable_parameter_summary


def test_supported_models_have_replaced_heads_and_frozen_early_features():
    for architecture in ("resnet34", "mobilenet_v2"):
        model = build_model(architecture, num_classes=7, pretrained=False)
        model.eval()
        output = model(torch.rand(1, 3, 64, 64))
        assert output.shape == (1, 7)
        summary = trainable_parameter_summary(model)
        assert 0 < summary["trainable"] < summary["total"]
        assert target_layer(model, architecture) is not None
        if architecture == "resnet34":
            assert not any(p.requires_grad for p in model.backbone.layer4[-2].parameters())
            assert all(p.requires_grad for p in model.backbone.layer4[-1].parameters())
        else:
            assert not any(p.requires_grad for p in model.backbone.features[-2].parameters())
            assert all(p.requires_grad for p in model.backbone.features[-1].parameters())
