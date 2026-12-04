"""
resnet.py
Phase 5: ResNet50 Transfer Learning Model.

Uses ImageNet-pretrained ResNet-50 backbone with frozen early feature layers
and a customized classification head for histopathology binary classification.
"""

import torch
import torch.nn as nn
from torchvision import models


class ResNet50Transfer(nn.Module):
    def __init__(self, num_classes=2, freeze_backbone=True, dropout_rate=0.3):
        super(ResNet50Transfer, self).__init__()
        
        # Load pretrained ResNet50
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        
        # Freeze early layers
        if freeze_backbone:
            for name, param in self.backbone.named_parameters():
                if not name.startswith("layer4") and not name.startswith("fc"):
                    param.requires_grad = False

        in_features = self.backbone.fc.in_features
        # Replace the original classification head
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate * 0.7),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)

    def get_last_conv_layer(self):
        """Returns the final convolutional layer of ResNet-50 for Grad-CAM."""
        return self.backbone.layer4[-1].conv3


def build_resnet50(num_classes=2, freeze_backbone=True):
    return ResNet50Transfer(num_classes=num_classes, freeze_backbone=freeze_backbone)
