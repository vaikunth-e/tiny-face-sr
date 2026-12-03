"""Desktop-first residual face reconstruction at three or eight times input size"""

from torch import nn


class ResidualBlock(nn.Module):
    """Two convolutions refine features without removing the input path"""

    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        """Add the scaled two-convolution correction to incoming features"""
        return x + self.layers(x) * 0.1


class FaceSR(nn.Module):
    """Learn an RGB correction with 64 features and 16 residual blocks by default"""

    def __init__(self, channels=64, blocks=16, scale=8):
        super().__init__()
        if channels < 4 or blocks < 1 or scale not in (3, 8):
            raise ValueError("Invalid face network geometry")
        self.input = nn.Conv2d(3, channels, 3, padding=1)
        self.body = nn.Sequential(*(ResidualBlock(channels) for _ in range(blocks)))
        self.body_out = nn.Conv2d(channels, channels, 3, padding=1)
        stages = []
        for factor in [3] if scale == 3 else [2, 2, 2]:
            stages.extend(
                (
                    nn.Conv2d(channels, channels * factor * factor, 3, padding=1),
                    nn.PixelShuffle(factor),
                )
            )
        self.upsample = nn.Sequential(*stages)
        self.output = nn.Conv2d(channels, 3, 3, padding=1)
        # begin exactly at bicubic, then learn corrections in normalized RGB units
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, low, bicubic):
        """Enlarge features and add the RGB correction to the supplied bicubic image"""
        features = self.input(low)
        features = features + self.body_out(self.body(features))
        correction = self.output(self.upsample(features))
        if correction.shape != bicubic.shape:
            raise ValueError("Bicubic dimensions do not match generator output")
        return bicubic + correction
