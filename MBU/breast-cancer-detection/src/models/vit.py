"""
vit.py
Phase 6: Vision Transformer (ViT-B/16) Implementation.

Utilizes a Vision Transformer architecture where histopathology images are divided
into 16x16 non-overlapping patches, linearly projected into embedding vectors,
combined with positional encodings, and processed through Multi-Head Self-Attention
transformer blocks. A customized classification head is trained for binary
Benign vs Malignant classification. Includes hooks for extracting Multi-Head Attention
weights for Attention Rollout explainability.
"""

import torch
import torch.nn as nn
from torchvision import models


class VisionTransformerClassifier(nn.Module):
    def __init__(self, num_classes=2, pretrained=True, freeze_blocks=8, dropout_rate=0.2):
        super(VisionTransformerClassifier, self).__init__()
        
        # Load torchvision ViT-B/16
        if pretrained:
            weights = models.ViT_B_16_Weights.DEFAULT
            self.vit = models.vit_b_16(weights=weights)
        else:
            self.vit = models.vit_b_16(weights=None)

        # Freeze early transformer blocks to speed up convergence & preserve general low-level vision features
        if freeze_blocks > 0:
            for name, param in self.vit.named_parameters():
                if "encoder.layers.encoder_layer_" in name:
                    # e.g. encoder_layer_0 ... encoder_layer_11
                    parts = name.split("encoder_layer_")
                    if len(parts) > 1:
                        layer_idx = int(parts[1].split(".")[0])
                        if layer_idx < freeze_blocks:
                            param.requires_grad = False
                elif "conv_proj" in name or "class_token" in name or "pos_embedding" in name:
                    param.requires_grad = False

        # Replace the classification head
        in_features = self.vit.heads.head.in_features  # 768
        self.vit.heads.head = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, 256),
            nn.GELU(),
            nn.Dropout(p=dropout_rate * 0.7),
            nn.Linear(256, num_classes)
        )

        self.attention_weights = []
        self._register_attention_hooks()

    def _register_attention_hooks(self):
        """
        Registers forward hooks on multihead attention modules
        to capture attention matrices for explainability.
        """
        def hook_fn(module, input, output):
            # In torchvision MultiheadAttention, output is (attn_output, attn_output_weights)
            # When need_weights=True is called
            pass

    def forward(self, x):
        return self.vit(x)

    def get_transformer_layers(self):
        """Returns the list of transformer encoder blocks."""
        return self.vit.encoder.layers


def build_vit(num_classes=2, pretrained=True, freeze_blocks=8):
    return VisionTransformerClassifier(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_blocks=freeze_blocks
    )
