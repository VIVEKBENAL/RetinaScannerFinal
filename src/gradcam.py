"""Stage 4: Grad-CAM explainability heatmap generation for EfficientNet-B0."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from src.config import IMAGE_SIZE
from src.preprocess import preprocess_fundus_pil, to_normalized_chw


def _apply_jet_colormap(heatmap: np.ndarray) -> np.ndarray:
    """Map a [0, 1] 2D float array to an RGB uint8 heatmap without external plotting libs."""
    h = np.clip(heatmap, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * h - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * h - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * h - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def generate_gradcam(
    model: nn.Module,
    image: Image.Image,
    device: torch.device | str = "cpu",
    image_size: int = IMAGE_SIZE,
    alpha: float = 0.40,
) -> Tuple[float, Image.Image, Image.Image, np.ndarray]:
    """Run forward + backward Grad-CAM on a fundus PIL image.

    Returns ``(probability, preprocessed_rgb, overlay_rgb, raw_heatmap_01)``.
    """
    dev = torch.device(device)
    model.eval()

    processed = preprocess_fundus_pil(image, size=image_size)
    chw = to_normalized_chw(processed)
    input_tensor = torch.from_numpy(chw).unsqueeze(0).to(dev)

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    target_layer = model.features[-1]

    def fwd_hook(_module: nn.Module, _inp: tuple, out: torch.Tensor) -> None:
        activations.append(out.detach())

    def bwd_hook(_module: nn.Module, _grad_in: tuple, grad_out: tuple) -> None:
        gradients.append(grad_out[0].detach())

    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logit = model(input_tensor)
            prob = float(torch.sigmoid(logit).item())
            logit[0, 0].backward()
    finally:
        h_fwd.remove()
        h_bwd.remove()

    if not activations or not gradients:
        raise RuntimeError("Grad-CAM hooks failed to capture activations or gradients.")

    act = activations[0]  # (1, C, H', W')
    grad = gradients[0]  # (1, C, H', W')
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = (weights * act).sum(dim=1, keepdim=True)
    cam = F.relu(cam)
    cam_up = F.interpolate(
        cam,
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
    )
    cam_np = cam_up.squeeze().cpu().numpy().astype(np.float32)

    cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
    if cam_max - cam_min > 1e-8:
        cam_norm = (cam_np - cam_min) / (cam_max - cam_min)
    else:
        cam_norm = np.zeros_like(cam_np, dtype=np.float32)

    base_arr = np.asarray(processed, dtype=np.float32)
    # Keep dark padded borders black so heatmap highlights only the retinal field.
    fg_mask = (np.max(base_arr, axis=2, keepdims=True) > 8.0).astype(np.float32)
    heat_rgb = _apply_jet_colormap(cam_norm).astype(np.float32)

    blended = base_arr * (1.0 - alpha * fg_mask) + heat_rgb * (alpha * fg_mask)
    overlay_img = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")
    return prob, processed, overlay_img, cam_norm
