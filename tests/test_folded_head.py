"""Verify affine folding including true borders and refuse nonlinear heads"""

import pytest
import torch
from tinysr.models.face_sr import FaceSR
from tinysr.models.folded_head import extract_head, fold
from torch import nn


@pytest.fixture(scope="module")
def folded():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(13)
    model = FaceSR(4, 1, 8).double()
    for layer in model.modules():
        if isinstance(layer, nn.Conv2d):
            nn.init.normal_(layer.weight, std=0.07)
            nn.init.normal_(layer.bias, std=0.04)
    yield extract_head(model), fold(model)
    torch.set_num_threads(previous)


@pytest.mark.parametrize("size", [(5, 5), (6, 9), (12, 7)])
def test_affine_fold_preserves_bias_and_edges(folded, size):
    head, collapsed = folded
    x = torch.randn(1, 4, *size, dtype=torch.float64)
    torch.testing.assert_close(head(x), collapsed(x), atol=1e-11, rtol=1e-11)
    assert collapsed.kernel.numel() == 3 * 64 * 4 * 25


def test_refuse_nonlinear_head():
    model = FaceSR(4, 1, 8)
    model.upsample.add_module("activation", nn.ReLU())
    with pytest.raises(ValueError, match="unactivated"):
        fold(model)
