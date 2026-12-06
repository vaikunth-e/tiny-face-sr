"""Check that direct enlargement never silently reduces the selected crop"""

import json
import zipfile

import numpy as np
import pytest
from PIL import Image, ImageChops

from tinysr.camera.alignment import crop_from_rectangle
from tinysr.evaluation import campaign_review


@pytest.mark.parametrize("scale", [3, 8])
def test_enlargement_uses_original_pixels_and_saves_full_output(
    tmp_path, monkeypatch, scale
):
    seen = []

    def predict(image):
        # record the actual input so a hidden half-size pass fails this test
        seen.append(image.copy())
        return np.zeros(
            (image.height * scale, image.width * scale, 3), dtype=np.float32
        )

    predict.scale = scale
    monkeypatch.setattr(
        campaign_review, "load_predictor", lambda *_: (predict, {"scale": scale})
    )
    source = Image.new("RGB", (128, 128), "steelblue")
    source.putpixel((19, 27), (255, 10, 15))
    _, output = campaign_review.selected_review(
        source,
        crop_from_rectangle((0, 0, 128, 128)),
        "fixture.pt",
        tmp_path / "review",
        enlarge_only=True,
    )
    folder = output / "local_only/sample_001"
    original = Image.open(folder / "original_crop.png")
    assert len(seen) == 1 and seen[0].size == original.size == (128, 128)
    assert ImageChops.difference(seen[0], original).getbbox() is None
    assert Image.open(folder / f"native_{scale}x_model.png").size == (128 * scale,) * 2
    assert not list(folder.glob("reduced*")) and not list(folder.glob("recover*"))
    with zipfile.ZipFile(output / "metrics_only.zip") as archive:
        report = json.loads(archive.read("metrics.json"))
    assert report["samples"][0]["input_side"] == 128
    assert not report["samples"][0]["has_hr_reference"]
