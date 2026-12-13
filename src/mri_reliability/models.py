"""Backbone construction (moved from the original ``code/common.py``).

ImageNet-pretrained weights are the timm release files listed in docs/MODELS.md; they are loaded
from ``$MRI_WEIGHTS_DIR`` and are not redistributed with this repository.
"""
import os
import torch
import timm

from .config import WEIGHTS_DIR

WEIGHTS = {
    "resnet18": os.path.join(WEIGHTS_DIR, "resnet18_a1_0.pth"),
    "efficientnet_b0": os.path.join(WEIGHTS_DIR, "efficientnet_b0_ra-3dd342df.pth"),
}


def build_model(arch, num_classes=4, drop_rate=0.2, pretrained=True):
    m = timm.create_model(arch, pretrained=False, num_classes=1000, drop_rate=drop_rate)
    if pretrained:
        m.load_state_dict(torch.load(WEIGHTS[arch], map_location="cpu"))
    m.reset_classifier(num_classes)
    return m


def cam_layer(model, arch):
    return model.layer4 if arch.startswith("resnet") else model.conv_head
