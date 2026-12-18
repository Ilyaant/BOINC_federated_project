from __future__ import annotations

import timm
from torch import nn


def create_model(
    num_classes: int = 5,
    pretrained: bool = True,
    grayscale: bool = True,
    freeze_backbone: bool = False,
    dropout: float = 0.0,
    drop_path_rate: float = 0.1,
) -> nn.Module:
    # timm adapts pretrained stem weights to in_chans=1.
    model = timm.create_model(
        "fastvit_t8.apple_in1k",
        pretrained=pretrained,
        in_chans=1 if grayscale else 3,
        num_classes=num_classes,
        drop_rate=dropout,
        drop_path_rate=drop_path_rate,
    )

    if freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.get_classifier().parameters():
            parameter.requires_grad = True

    return model


def build_model(cfg: dict, *, pretrained: bool = False) -> nn.Module:
    """Construct the architecture without downloading weights when loading a state."""
    model = cfg["model"]
    return create_model(
        num_classes=model["num_classes"],
        pretrained=pretrained,
        grayscale=cfg["dataset"]["grayscale"],
        freeze_backbone=model["freeze_backbone"],
        dropout=model["dropout"],
        drop_path_rate=model["drop_path_rate"],
    )


__all__ = ["build_model", "create_model"]
