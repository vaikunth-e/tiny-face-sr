"""Study floating-point head folding without assuming quantized equivalence"""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


def extract_head(model):
    """Copy only the unactivated residual 8x enlargement section"""
    head = nn.Sequential(deepcopy(model.upsample), deepcopy(model.output))
    leaves = [m for m in head.modules() if not list(m.children())]
    if [type(m) for m in leaves] != [nn.Conv2d, nn.PixelShuffle] * 3 + [nn.Conv2d]:
        raise ValueError("Only the unactivated residual 8x head can be folded")
    if any(m.upscale_factor != 2 for m in leaves if isinstance(m, nn.PixelShuffle)):
        raise ValueError("Expected three 2x pixel shuffles")
    if any(
        m.kernel_size != (3, 3)
        or m.padding != (1, 1)
        or m.stride != (1, 1)
        or m.dilation != (1, 1)
        or m.groups != 1
        for m in leaves
        if isinstance(m, nn.Conv2d)
    ):
        raise ValueError("Expected ordinary same-padded 3x3 convolutions")
    return head.eval().requires_grad_(False)


class FoldedHead(nn.Module):
    """Represent the affine head with one 5x5 convolution and exact original-head boundary strips"""

    def __init__(self, kernel, bias, head):
        super().__init__()
        self.register_buffer("kernel", kernel)
        self.register_buffer("bias", bias)
        self.boundary_head = head

    def forward(self, features):
        h, w = features.shape[-2:]
        if min(h, w) < 5:
            raise ValueError(
                "The fixed boundary template requires input sides of at least five"
            )
        result = F.pixel_shuffle(
            F.conv2d(features, self.kernel, self.bias, padding=2), 8
        )
        # padding removes intermediate paths near true edges, so a bias-only correction is insufficient
        result[:, :, :16, :] = self.boundary_head(features[:, :, :4, :])[:, :, :16, :]
        result[:, :, -16:, :] = self.boundary_head(features[:, :, -4:, :])[
            :, :, -16:, :
        ]
        result[:, :, :, :16] = self.boundary_head(features[:, :, :, :4])[:, :, :, :16]
        result[:, :, :, -16:] = self.boundary_head(features[:, :, :, -4:])[
            :, :, :, -16:
        ]
        return result


def fold(model, progress=None):
    """Derive an affine FP64 mapping; all original INT8 rounding is deliberately absent"""
    head = extract_head(model).cpu().double()
    channels = next(m for m in head.modules() if isinstance(m, nn.Conv2d)).in_channels
    features = torch.zeros(1, channels, 7, 7, dtype=torch.float64, requires_grad=True)
    output = head(features)
    weights, biases = [], []
    for color in range(3):
        for y in range(8):
            for x in range(8):
                value = output[0, color, 24 + y, 24 + x]
                gradient = torch.autograd.grad(value, features, retain_graph=True)[0]
                outside = gradient.clone()
                outside[:, :, 1:6, 1:6] = 0
                if outside.abs().max() > 1e-12:
                    raise ValueError("Head support exceeds a 5x5 low-resolution kernel")
                weights.append(gradient[0, :, 1:6, 1:6].detach())
                biases.append(value.detach())
            if progress:
                progress(len(weights), 192)
    kernel, bias = torch.stack(weights), torch.stack(biases)
    return FoldedHead(kernel, bias, head)
