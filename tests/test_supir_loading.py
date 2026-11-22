"""Verify exact text-weight initialization and fail-closed upstream factory restoration"""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from tinysr.models.supir_loading import local_openclip_weights


class TextWitness(torch.nn.Module):
    """Represent used text parameters and an unused visual branch independently"""

    def __init__(self):
        super().__init__()
        self.visual = torch.nn.Linear(2, 2)
        self.ln_final = torch.nn.LayerNorm(2)
        self.text_projection = torch.nn.Parameter(torch.zeros(2, 2))


def fixture(tmp_path, missing=False, wrong_shape=False):
    values = {
        "conditioner.embedders.1.model.text_projection": torch.full(
            (2, 2), 0.25, dtype=torch.float16
        ),
        "conditioner.embedders.1.model.ln_final.weight": torch.tensor(
            [2, 3], dtype=torch.float16
        ),
        "conditioner.embedders.1.model.ln_final.bias": torch.tensor(
            [4, 5], dtype=torch.float16
        ),
        "unrelated.weight": torch.ones(1),
    }
    if missing:
        values.pop("conditioner.embedders.1.model.text_projection")
    if wrong_shape:
        values["conditioner.embedders.1.model.text_projection"] = torch.zeros(3, 3)
    checkpoint = tmp_path / "base.safetensors"
    save_file(values, checkpoint)
    calls = []

    def construct(name, **kwargs):
        calls.append((name, kwargs))
        assert kwargs["pretrained"] is None
        return TextWitness(), "train_transform", "validation_transform"

    return checkpoint, SimpleNamespace(create_model_and_transforms=construct), calls


def test_all_text_tensors_loaded_exactly_from_local_sdxl(tmp_path):
    checkpoint, library, calls = fixture(tmp_path)
    original = library.create_model_and_transforms
    with local_openclip_weights(library, checkpoint) as audit:
        network, first, second = library.create_model_and_transforms(
            "ViT-bigG-14", pretrained="laion2b_s39b_b160k", device="cpu"
        )
        assert torch.equal(network.text_projection, torch.full((2, 2), 0.25))
        assert torch.equal(network.ln_final.weight, torch.tensor([2.0, 3.0]))
        assert torch.equal(network.ln_final.bias, torch.tensor([4.0, 5.0]))
        assert first == "train_transform" and second == "validation_transform"
        assert audit["text_tensors_loaded"] == 3
    assert len(calls) == 1
    assert library.create_model_and_transforms is original


@pytest.mark.parametrize("missing,wrong_shape", [(True, False), (False, True)])
def test_missing_or_incompatible_text_state_rejected(tmp_path, missing, wrong_shape):
    checkpoint, library, _ = fixture(tmp_path, missing, wrong_shape)
    original = library.create_model_and_transforms
    with pytest.raises(ValueError, match="lacks required|shapes differ"):
        with local_openclip_weights(library, checkpoint):
            library.create_model_and_transforms(
                "ViT-bigG-14", pretrained="laion2b_s39b_b160k"
            )
    assert library.create_model_and_transforms is original


def test_factory_restored_after_upstream_failure(tmp_path):
    checkpoint, library, _ = fixture(tmp_path)
    original = library.create_model_and_transforms
    with pytest.raises(RuntimeError, match="upstream failure"):
        with local_openclip_weights(library, checkpoint):
            library.create_model_and_transforms(
                "ViT-bigG-14", pretrained="laion2b_s39b_b160k"
            )
            raise RuntimeError("upstream failure")
    assert library.create_model_and_transforms is original


def test_unexpected_profile_and_unused_adapter_are_rejected(tmp_path):
    checkpoint, library, calls = fixture(tmp_path)
    original = library.create_model_and_transforms
    with pytest.raises(ValueError, match="Unexpected OpenCLIP"):
        with local_openclip_weights(library, checkpoint):
            library.create_model_and_transforms("different", pretrained="different")
    assert not calls
    with pytest.raises(ValueError, match="exactly one"):
        with local_openclip_weights(library, checkpoint):
            pass
    assert library.create_model_and_transforms is original


def test_second_encoder_initialization_is_not_silently_accepted(tmp_path):
    checkpoint, library, _ = fixture(tmp_path)
    with pytest.raises(ValueError, match="exactly one"):
        with local_openclip_weights(library, checkpoint):
            for _ in range(2):
                library.create_model_and_transforms(
                    "ViT-bigG-14", pretrained="laion2b_s39b_b160k"
                )
