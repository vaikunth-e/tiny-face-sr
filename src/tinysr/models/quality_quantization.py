"""Train an explicit residual correction graph with portable fake quantization"""

import torch
from torch import nn
from torch.nn import functional as F

from .quality_core import residual_core


class QuantRange(nn.Module):
    """Observe ranges containing zero and use TensorFlow's round-half-up grid"""

    def __init__(self, channels=0):
        super().__init__()
        shape = (channels,) if channels else ()
        self.register_buffer("lower", torch.full(shape, float("inf")))
        self.register_buffer("upper", torch.full(shape, -float("inf")))
        self.channels = channels
        self.observe = True
        self.enabled = True

    def forward(self, value):
        if self.observe:
            with torch.no_grad():
                if self.channels:
                    magnitude = value.detach().abs().flatten(1).amax(1).clamp_min(1e-7)
                    lower, upper = -magnitude, magnitude
                else:
                    lower = value.detach().amin().clamp_max(0)
                    upper = value.detach().amax().clamp_min(1e-7)
                self.lower.copy_(torch.minimum(self.lower, lower))
                self.upper.copy_(torch.maximum(self.upper, upper))
        if not self.enabled:
            return value
        if not torch.isfinite(self.lower).all():
            raise ValueError("Calibrate every fake-quant range before freezing it")
        if self.channels:
            step = (self.upper / 127).view(-1, 1, 1, 1)
            lower, upper = -127 * step, 127 * step
        else:
            step = (self.upper - self.lower).clamp_min(1e-7) / 255
            zero = torch.floor(-self.lower / step + 0.5).clamp(0, 255)
            lower, upper = -zero * step, (255 - zero) * step
        clipped = torch.maximum(torch.minimum(value, upper), lower)
        rounded = torch.floor((clipped - lower) / step + 0.5) * step + lower
        # preserve gradients inside the clipping interval without differentiating rounding
        return clipped + (rounded - clipped).detach()


class QuantizedStudent(nn.Module):
    """Keep the saved generator topology while simulating its correction-core INT8 path"""

    def __init__(self, model, config):
        super().__init__()
        if config.get("architecture", "residual") != "residual":
            raise ValueError("The quality study supports the residual student only")
        self.model, self.config = model, config
        self.ranges = nn.ModuleDict()
        self._create("low")
        for name, layer in model.named_modules():
            if isinstance(layer, nn.Conv2d):
                self._create(name + ".weight", layer.out_channels)
                self._create(name)
        for index in range(config["blocks"]):
            self._create(f"body.{index}.scaled")
            self._create(f"body.{index}.sum")
        self._create("body_sum")

    @staticmethod
    def key(name):
        return name.replace(".", "__")

    def _create(self, name, channels=0):
        self.ranges[self.key(name)] = QuantRange(channels)

    def quantize(self, value, name):
        return self.ranges[self.key(name)](value)

    def configure(self, observe, enabled=True):
        """Freeze ranges independently of train/eval mode and keep that choice explicit"""
        for quantizer in self.ranges.values():
            quantizer.observe, quantizer.enabled = observe, enabled

    def conv(self, value, name, relu=False):
        layer = self.model.get_submodule(name)
        weight = self.quantize(layer.weight, name + ".weight")
        value = F.conv2d(value, weight, layer.bias, padding=layer.padding)
        return self.quantize(F.relu(value) if relu else value, name)

    def scale(self, value, factor, name):
        return self.quantize(value * factor, name)

    def add(self, left, right, name):
        return self.quantize(left + right, name)

    def shuffle(self, value, factor):
        return F.pixel_shuffle(value, factor)

    def correction(self, low):
        return residual_core(self, self.config, self.quantize(low, "low"))

    def forward(self, low, base):
        return base + self.correction(low)

    def export_ranges(self):
        """Store original range endpoints so the TensorFlow graph nudges them identically"""
        return {
            name: {
                "lower": q.lower.detach().cpu().tolist(),
                "upper": q.upper.detach().cpu().tolist(),
                "channels": q.channels,
            }
            for name, q in self.ranges.items()
        }
