"""Independent AlexNet LPIPS 0.1 evaluation using official immutable assets"""

from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from tinysr.common.io import sha256

ASSETS = {
    "alexnet.pth": (
        "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth",
        "7be5be79",
    ),
    "lpips_alex.pth": (
        "https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/alex.pth",
        "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0",
    ),
}


def fetch_metrics(folder):
    """Download the official classifier and perceptual calibration once on CPU"""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in ASSETS.items():
        path = folder / name
        if not path.exists():
            partial = path.with_suffix(".part")
            torch.hub.download_url_to_file(url, partial, hash_prefix=digest)
            partial.replace(path)
        if not sha256(path).startswith(digest):
            raise ValueError(f"Perceptual metric asset failed its hash check: {name}")


class AlexLPIPS(nn.Module):
    """Evaluate the published LPIPS formula without importing Torchvision operators"""

    def __init__(self, folder, verify=True):
        super().__init__()
        folder = Path(folder)
        if verify:
            for name, (_, digest) in ASSETS.items():
                if not sha256(folder / name).startswith(digest):
                    raise ValueError(
                        "Run campaign assets to acquire verified LPIPS weights"
                    )
        # these layers match the official AlexNet feature indices exactly
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 11, stride=4, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(3, 2),
            nn.Conv2d(64, 192, 5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(3, 2),
            nn.Conv2d(192, 384, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(384, 256, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(),
        )
        saved = torch.load(
            folder / "alexnet.pth", map_location="cpu", weights_only=True
        )
        self.features.load_state_dict(
            {k: saved["features." + k] for k in self.features.state_dict()}, strict=True
        )
        calibration = torch.load(
            folder / "lpips_alex.pth", map_location="cpu", weights_only=True
        )
        for index in range(5):
            self.register_buffer(
                f"weight_{index}", calibration[f"lin{index}.model.1.weight"]
            )
        self.register_buffer(
            "shift", torch.tensor([-0.030, -0.088, -0.188])[None, :, None, None]
        )
        self.register_buffer(
            "scale", torch.tensor([0.458, 0.448, 0.450])[None, :, None, None]
        )
        self.requires_grad_(False)
        self.eval()

    def encode(self, image):
        """Convert RGB [0,1] into the five normalized official LPIPS feature maps"""
        value = (image * 2 - 1 - self.shift) / self.scale
        maps = []
        for index, layer in enumerate(self.features):
            value = layer(value)
            if index in (1, 4, 7, 9, 11):
                maps.append(
                    value / (value.square().sum(1, keepdim=True).sqrt() + 1e-10)
                )
        return maps

    def forward(self, prediction, target):
        """Return a mean perceptual distance; lower is closer to the reference"""
        left, right = self.encode(prediction), self.encode(target)
        return sum(
            F.conv2d((a - b).square(), getattr(self, f"weight_{i}")).mean()
            for i, (a, b) in enumerate(zip(left, right))
        )
