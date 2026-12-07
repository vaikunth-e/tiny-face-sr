"""Shared desktop FaceSR inference with spatially variable inputs"""

import numpy as np
from pathlib import Path
from PIL import Image
from tinysr.common.io import sha256


def load_predictor(checkpoint, device):
    """Load a PyTorch checkpoint or integer export for the shared photo comparisons"""
    if Path(checkpoint).suffix.lower() == ".tflite":
        from tinysr.models.face_lite import load_predictor as load_integer

        return load_integer(checkpoint)

    import torch
    from tinysr.common.device import select_device
    from tinysr.models.generative import generator

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = saved["model_config"]
    if cfg["input_size"] != 128:
        raise ValueError(
            "This comparison requires a checkpoint trained with nominal 128-pixel inputs"
        )
    selected = select_device(device)
    scale = cfg.get("scale", 8)
    model = generator({**cfg, "scale": scale}).to(selected).eval()
    model.load_state_dict(saved["model_state"], strict=True)

    def predict(canonical):
        # the compositor consumes normalized correction, not a complete RGB image
        """Return the normalized RGB correction at the saved checkpoint scale"""
        low = (
            torch.from_numpy(np.asarray(canonical).transpose(2, 0, 1).copy())
            .float()[None]
            .to(selected)
            / 255
        )
        base_image = canonical.resize(
            (canonical.width * scale, canonical.height * scale),
            Image.Resampling.BICUBIC,
        )
        base = (
            torch.from_numpy(np.asarray(base_image).transpose(2, 0, 1).copy())
            .float()[None]
            .to(selected)
            / 255
        )
        with torch.inference_mode():
            residual = model(low, base) - base
        return residual[0].permute(1, 2, 0).cpu().numpy()

    predict.scale = scale
    return predict, {
        "scale": scale,
        "architecture": cfg.get("architecture", "residual"),
        "checkpoint_sha256": sha256(checkpoint),
        "checkpoint_epoch": saved.get("epoch"),
        "channels": cfg["channels"],
        "blocks": cfg["blocks"],
    }


def reconstruct(low, predict):
    """Render the direct network result using the same residual units as composition"""
    scale = getattr(predict, "scale", 8)
    base = np.asarray(
        low.resize((low.width * scale, low.height * scale), Image.Resampling.BICUBIC),
        dtype=np.float32,
    )
    residual = np.asarray(predict(low), dtype=np.float32)
    if residual.shape != base.shape or not np.isfinite(residual).all():
        raise ValueError("Invalid model correction")
    return Image.fromarray(
        np.clip(np.floor(base + residual * 255 + 0.5), 0, 255).astype(np.uint8)
    )
