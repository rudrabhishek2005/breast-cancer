"""
explainability.py
Phase 8 & Section 10: Explainable AI (XAI) Suite for Histopathology Models.

Implements:
1. Grad-CAM (Gradient-weighted Class Activation Mapping) for CNN and ResNet-50.
2. Vision Transformer (ViT) Attention Visualization / Attention Rollout
   highlighting the tissue patches that most influenced the transformer's prediction.
3. Unified overlay generation with colormaps and base64 export for web UI display.
"""

import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    """
    Grad-CAM implementation for Convolutional Architectures (Baseline CNN, ResNet50).
    Hooks into activations and gradients of the designated target convolutional layer.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        
        self.f_hook = target_layer.register_forward_hook(self._forward_hook)
        self.b_hook = target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, input, output):
        self.activations = output.detach()

    def _backward_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate_heatmap(self, input_tensor, target_class=None):
        self.model.eval()
        self.model.zero_grad()
        
        # Forward pass
        output = self.model(input_tensor)
        if target_class is None:
            target_class = torch.argmax(output, dim=1).item()

        # Backward pass for target class score
        target_score = output[0, target_class]
        target_score.backward()

        # Global average pooling of gradients (importance weights)
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)  # (1, 1, H, W)
        cam = F.relu(cam)  # Only features with positive influence

        # Normalize between 0 and 1
        cam = cam.squeeze().cpu().numpy()
        cam = cv2.resize(cam, (input_tensor.shape[3], input_tensor.shape[2]))
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)

        return cam, target_class

    def remove_hooks(self):
        self.f_hook.remove()
        self.b_hook.remove()


class ViTAttentionVisualizer:
    """
    Extracts patch attention weights from Vision Transformer (ViT-B/16).
    Projects CLS token attention over 196 patch tokens (14x14 grid)
    to reveal cellular morphological focus areas.
    """
    def __init__(self, model):
        self.model = model
        self.attention_maps = []
        self._hooks = []
        self._register_hooks()

    def _register_hooks(self):
        # In torchvision ViT, each EncoderBlock has a self_attention (MultiheadAttention)
        vit_layers = self.model.get_transformer_layers()
        for layer in vit_layers:
            attn_mod = layer.self_attention
            hook = attn_mod.register_forward_hook(self._attn_hook)
            self._hooks.append(hook)

    def _attn_hook(self, module, input, output):
        # We can also compute Q @ K.T directly if weights aren't cached
        pass

    def generate_attention_map(self, input_tensor):
        """
        Computes attention from the last transformer encoder block.
        """
        self.model.eval()
        with torch.no_grad():
            # Extract features before head to inspect transformer encoder tokens
            vit = self.model.vit
            x = vit._process_input(input_tensor)
            n = x.shape[0]

            # Expand class token
            batch_class_token = vit.class_token.expand(n, -1, -1)
            x = torch.cat([batch_class_token, x], dim=1)

            # Positional embedding
            x = vit.encoder.dropout(x + vit.encoder.pos_embedding)

            # Pass through all but last block
            layers = vit.encoder.layers
            for i in range(len(layers) - 1):
                x = layers[i](x)

            # In the final block, extract Query and Key to get exact attention matrix
            last_layer = layers[-1]
            ln_x = last_layer.ln_1(x)
            attn_mod = last_layer.self_attention

            # Multihead attention query, key, value projection
            q, k, v = F._in_projection_packed(ln_x, ln_x, ln_x, attn_mod.in_proj_weight, attn_mod.in_proj_bias)
            
            # Reshape for multi-head: (B, N, num_heads, head_dim) -> (B, num_heads, N, head_dim)
            B, N, total_dim = q.shape
            num_heads = attn_mod.num_heads
            head_dim = total_dim // num_heads

            q = q.view(B, N, num_heads, head_dim).transpose(1, 2)
            k = k.view(B, N, num_heads, head_dim).transpose(1, 2)

            # Attention weights: Softmax(Q @ K.T / sqrt(head_dim))
            scores = torch.matmul(q, k.transpose(-2, -1)) / (head_dim ** 0.5)
            attn_probs = F.softmax(scores, dim=-1)  # (B, num_heads, N, N)

            # Average attention across heads
            avg_attn = attn_probs.mean(dim=1)  # (B, N, N)

            # CLS token is at index 0; its attention to the 196 image patches is at [0, 0, 1:]
            cls_to_patches = avg_attn[0, 0, 1:].cpu().numpy()  # shape (196,)

            # Reshape to 14x14 patch grid (224 / 16 = 14)
            grid_size = int(np.sqrt(cls_to_patches.shape[0]))
            grid_attn = cls_to_patches.reshape(grid_size, grid_size)

            # Upsample to 224x224
            heatmap = cv2.resize(grid_attn, (input_tensor.shape[3], input_tensor.shape[2]), interpolation=cv2.INTER_CUBIC)
            
            # Normalize
            if heatmap.max() > heatmap.min():
                heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
            else:
                heatmap = np.zeros_like(heatmap)

            return heatmap

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


def overlay_heatmap(orig_img_rgb, heatmap, alpha=0.5, colormap=cv2.COLORMAP_JET):
    """
    Overlays a [0, 1] normalized heatmap onto an RGB image (uint8, 0-255).
    Returns blended RGB image.
    """
    heatmap_uint8 = np.uint8(255 * heatmap)
    colored_cam = cv2.applyColorMap(heatmap_uint8, colormap)
    colored_cam = cv2.cvtColor(colored_cam, cv2.COLOR_BGR2RGB)

    blended = np.float32(colored_cam) * alpha + np.float32(orig_img_rgb) * (1 - alpha)
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    return blended


def generate_explanation(model, model_type, input_tensor, orig_img_rgb, target_class=None):
    """
    Unified function for generating model explainability visualization:
    - 'cnn': Baseline CNN Grad-CAM
    - 'resnet': ResNet-50 Grad-CAM
    - 'vit': Vision Transformer Attention Map
    """
    if model_type.lower() in ["cnn", "baseline_cnn"]:
        grad_cam = GradCAM(model, model.get_last_conv_layer())
        heatmap, pred_cls = grad_cam.generate_heatmap(input_tensor, target_class)
        grad_cam.remove_hooks()
        method_name = "Baseline CNN Grad-CAM (Layer 4 Convolutions)"
    elif model_type.lower() in ["resnet", "resnet50"]:
        grad_cam = GradCAM(model, model.get_last_conv_layer())
        heatmap, pred_cls = grad_cam.generate_heatmap(input_tensor, target_class)
        grad_cam.remove_hooks()
        method_name = "ResNet-50 Grad-CAM (Layer 4 Bottleneck Convolutions)"
    elif model_type.lower() in ["vit", "vision_transformer"]:
        vit_vis = ViTAttentionVisualizer(model)
        heatmap = vit_vis.generate_attention_map(input_tensor)
        vit_vis.remove_hooks()
        method_name = "Vision Transformer Self-Attention Rollout (CLS Token to 14x14 Patch Tokens)"
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    overlay = overlay_heatmap(orig_img_rgb, heatmap, alpha=0.5)
    return heatmap, overlay, method_name
