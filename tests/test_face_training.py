"""Verify retained eight-times model geometry and original-image preparation"""

import json
import numpy as np
from PIL import Image
import pytest


def test_model_shape_and_initial_baseline():
    torch = pytest.importorskip("torch")
    from tinysr.models.face_sr import FaceSR

    model = FaceSR(4, 1)
    low = torch.rand(1, 3, 8, 8)
    base = torch.rand(1, 3, 64, 64)
    assert torch.equal(model(low, base), base)
    assert sum(p.numel() for p in FaceSR().parameters()) == 1665283


def test_eight_times_zero_correction_preserves_bicubic():
    pytest.importorskip("cv2")
    from tinysr.camera.alignment import compose_aligned, crop_from_rectangle

    source = Image.new("RGB", (320, 240), (100, 50, 70))
    output = compose_aligned(
        source,
        crop_from_rectangle((100, 50, 120, 120)),
        lambda _: np.zeros((1024, 1024, 3)),
        size=128,
        scale=8,
    )
    assert output.size == (2560, 1920)
    assert np.array_equal(
        np.asarray(output),
        np.asarray(source.resize(output.size, Image.Resampling.BICUBIC)),
    )


def test_preparation_excludes_test_and_detects_changed_data(tmp_path):
    from tinysr.data.face_pairs import prepare

    source = tmp_path / "originals"
    source.mkdir()
    for i in (1, 2, 3):
        Image.new("RGB", (1024, 1024), (30 * i, 40, 50)).save(source / f"{i}.png")
    manifest = tmp_path / "membership.json"
    manifest.write_text(
        json.dumps(
            {
                "pairs": [
                    {"id": 1, "split": "train"},
                    {"id": 2, "split": "val"},
                    {"id": 3, "split": "test"},
                ]
            }
        )
    )
    output = tmp_path / "staged"
    prepare(source, output, manifest)
    rows = json.loads((output / "pairs.json").read_text())["rows"]
    assert [r["id"] for r in rows] == [1, 2]
    prepare(source, output, manifest)
    (output / "train/00001.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        prepare(source, output, manifest)
