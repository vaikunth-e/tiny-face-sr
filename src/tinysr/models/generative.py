"""Convolutional generators and a training-only patch discriminator"""

import torch
from torch import nn
from torch.nn import functional as F

from .face_sr import FaceSR


class DenseBlock(nn.Module):
    """Grow features through four concatenations, then predict a scaled correction"""

    def __init__(self, channels, growth=32):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Conv2d(
                channels + i * growth, growth if i < 4 else channels, 3, padding=1
            )
            for i in range(5)
        )
        # scaled Kaiming weights follow the stable residual-dense initialization recipe
        with torch.no_grad():
            for layer in self.layers:
                nn.init.kaiming_normal_(layer.weight)
                layer.weight.mul_(0.1)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        """Concatenate new features before predicting the scaled dense correction"""
        values = [x]
        for layer in self.layers[:-1]:
            values.append(F.leaky_relu(layer(torch.cat(values, 1)), 0.2))
        return x + self.layers[-1](torch.cat(values, 1)) * 0.2


class RRDB(nn.Module):
    """Use three residual dense blocks inside an additional residual path"""

    def __init__(self, channels):
        super().__init__()
        self.blocks = nn.Sequential(*(DenseBlock(channels) for _ in range(3)))

    def forward(self, x):
        """Apply three dense blocks inside the outer scaled skip path"""
        return x + self.blocks(x) * 0.2


class DenseSR(nn.Module):
    """ESRGAN-style dense body with explicit 3x or 8x residual RGB output"""

    def __init__(self, channels=64, blocks=23, scale=8):
        super().__init__()
        self.input = nn.Conv2d(3, channels, 3, padding=1)
        self.body = nn.Sequential(*(RRDB(channels) for _ in range(blocks)))
        self.body_out = nn.Conv2d(channels, channels, 3, padding=1)
        factors = [3] if scale == 3 else [2, 2, 2]
        self.upsample = nn.Sequential(
            *[
                layer
                for factor in factors
                for layer in (
                    nn.Conv2d(channels, channels * factor * factor, 3, padding=1),
                    nn.PixelShuffle(factor),
                    nn.LeakyReLU(0.2),
                )
            ]
        )
        self.output = nn.Conv2d(channels, 3, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, low, base):
        """Enlarge the dense-body features and add their RGB correction to bicubic"""
        x = self.input(low)
        return base + self.output(self.upsample(x + self.body_out(self.body(x))))


def generator(config):
    """Build one scale-specific generator without changing the legacy default"""
    if config["scale"] not in (3, 8) or config["channels"] < 4 or config["blocks"] < 1:
        raise ValueError("Unsupported generator geometry")
    kind = config.get("architecture", "residual")
    if kind not in ("residual", "dense"):
        raise ValueError("Unknown generator architecture")
    cls = FaceSR if kind == "residual" else DenseSR
    return cls(config["channels"], config["blocks"], scale=config["scale"])


def initialize(model, config, checkpoint):
    """Transfer a complete 8x model or its exact matching feature-extraction body"""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    source = saved["model_config"]
    if source.get("architecture", "residual") != config["architecture"] or any(
        source[k] != config[k] for k in ("channels", "blocks")
    ):
        raise ValueError("Transfer requires matching generator geometry")
    if source.get("scale", 8) == config["scale"]:
        model.load_state_dict(saved["model_state"], strict=True)
        return "full_generator"
    if config["architecture"] != "residual":
        raise ValueError("Cross-scale transfer requires a matching residual body")
    # scale-specific enlargement weights must never be silently partly loaded
    state = {
        k: v
        for k, v in saved["model_state"].items()
        if k.startswith(("input.", "body.", "body_out."))
    }
    expected = {
        k for k in model.state_dict() if k.startswith(("input.", "body.", "body_out."))
    }
    if set(state) != expected:
        raise ValueError("Transfer body is incomplete")
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys or any(
        k.startswith(("input.", "body.", "body_out.")) for k in result.missing_keys
    ):
        raise ValueError("Invalid body transfer")
    return "feature_body_only"


class PatchDiscriminator(nn.Module):
    """Judge local photographic texture, conditioned on the observed bicubic image"""

    def __init__(self, width=32):
        super().__init__()
        layers = []
        channels = 6
        for i, output in enumerate((width, width * 2, width * 4, width * 4)):
            layers += [
                nn.utils.spectral_norm(
                    nn.Conv2d(channels, output, 3, stride=2, padding=1)
                ),
                nn.LeakyReLU(0.2),
            ]
            channels = output
        self.layers = nn.Sequential(*layers, nn.Conv2d(channels, 1, 3, padding=1))

    def forward(self, image, condition):
        """Score texture after concatenating RGB with its bicubic condition"""
        return self.layers(torch.cat((image, condition), 1))
