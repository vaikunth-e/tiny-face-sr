"""Frozen VGG feature feedback and conditional adversarial training"""

from pathlib import Path
from tinysr.common.io import sha256
import torch
from torch import nn
from torch.nn import functional as F

VGG_URL = "https://download.pytorch.org/models/vgg19-dcbb9e9d.pth"


def fetch_vgg(output):
    """Acquire official VGG19 weights before scheduling GPU work"""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        VGGFeatures(output)
        return
    temporary = output.with_suffix(".part")
    torch.hub.download_url_to_file(VGG_URL, temporary, hash_prefix="dcbb9e9d")
    VGGFeatures(temporary)
    temporary.replace(output)


class VGGFeatures(nn.Module):
    """Compare pre-activation conv2_2 and conv5_4 features with fixed weights"""

    def __init__(self, checkpoint, verify=True):
        super().__init__()
        if verify and not sha256(checkpoint).startswith("dcbb9e9d"):
            raise ValueError(
                "Use the verified official VGG19 asset from campaign assets"
            )
        layers, previous = [], 3
        for channels in (
            64,
            64,
            "pool",
            128,
            128,
            "pool",
            256,
            256,
            256,
            256,
            "pool",
            512,
            512,
            512,
            512,
            "pool",
            512,
            512,
            512,
            512,
        ):
            if channels == "pool":
                layers.append(nn.MaxPool2d(2))
            else:
                layers.extend(
                    (
                        nn.Conv2d(previous, channels, 3, padding=1),
                        nn.ReLU(inplace=False),
                    )
                )
                previous = channels
        self.layers = nn.Sequential(*layers[:35])
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        wanted = {k: saved["features." + k] for k in self.layers.state_dict()}
        self.layers.load_state_dict(wanted, strict=True)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        )
        self.requires_grad_(False)
        self.eval()

    def forward(self, image):
        """Normalize ImageNet RGB and return the two pre-activation VGG feature maps"""
        value = (image - self.mean) / self.std
        results = []
        for i, layer in enumerate(self.layers):
            value = layer(value)
            if i in (7, 34):
                results.append(value)
        return results

    def distance(self, prediction, target):
        """Keep prediction gradients while comparing with detached target features"""
        fake = self(prediction)
        with torch.no_grad():
            real = self(target)
        return sum(F.l1_loss(a, b) for a, b in zip(fake, real)) / len(fake)


def patch_triplet(prediction, target, condition, size=256, random=True):
    """Take identical spatial regions from generated, real and observed images"""
    side = min(size, prediction.shape[-1], prediction.shape[-2])
    height, width = prediction.shape[-2:]
    top = (
        int(torch.randint(height - side + 1, ()).item())
        if random
        else (height - side) // 2
    )
    left = (
        int(torch.randint(width - side + 1, ()).item())
        if random
        else (width - side) // 2
    )
    return tuple(
        x[..., top : top + side, left : left + side]
        for x in (prediction, target, condition)
    )


def feature_loss(features, prediction, target, patch_prediction, patch_target):
    """Combine overall face structure with full-resolution local texture feedback"""
    side = min(256, prediction.shape[-1])
    global_prediction = F.interpolate(
        prediction, (side, side), mode="bilinear", align_corners=False, antialias=True
    )
    global_target = F.interpolate(
        target, (side, side), mode="bilinear", align_corners=False, antialias=True
    )
    return (
        features.distance(global_prediction, global_target)
        + features.distance(patch_prediction, patch_target)
    ) / 2
