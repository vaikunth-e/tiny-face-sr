"""Check full-face geometry, export reuse and calibration membership"""

import json
import zipfile

import numpy as np
from PIL import Image
import pytest

from tinysr.evaluation.quantized_faces import prepare, review, sheet


def test_sheet_keeps_the_complete_source_image(tmp_path):
    for name in ("original", "reference", "input", "bicubic", "torch", "fp32", "int8"):
        size = 128 if name == "input" else 1024
        image = Image.new("RGB", (size, size), (30, 40, 50))
        image.putpixel((0, 0), (255, 0, 0))
        image.save(tmp_path / (name + ".png"))
    sheet(tmp_path, 128)
    with Image.open(tmp_path / "comparison.png") as image:
        assert image.size == (1536, 1104)
    with Image.open(tmp_path / "original.png") as original:
        assert original.size == (1024, 1024)
        assert original.getpixel((0, 0)) == (255, 0, 0)


def test_real_exports_resize_to_whole_faces_without_reconversion(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorflow")
    from tinysr.evaluation.deployment import prepare as old_prepare
    from tinysr.conversion.face import convert
    from tinysr.models.generative import generator
    from tinysr.common.io import sha256

    torch.set_num_threads(2)
    torch.manual_seed(6)
    config = {
        "architecture": "residual",
        "channels": 4,
        "blocks": 1,
        "scale": 8,
        "input_size": 128,
    }
    model = generator(config).eval()
    with torch.no_grad():
        model.output.weight.normal_(0, 0.01)
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "model_config": config,
            "model_state": model.state_dict(),
            "epoch": 17,
            "step": 170000,
            "objective": "gan",
            "weight_selection": "ema",
        },
        checkpoint,
    )
    images = tmp_path / "ffhq"
    images.mkdir()
    yy, xx = np.mgrid[:1024, :1024]
    for number in range(12):
        rgb = np.stack(
            ((xx // 8 + number * 5) % 256, yy // 8, np.full_like(xx, 80 + number)), 2
        ).astype(np.uint8)
        Image.fromarray(rgb).save(images / f"{number:05}.png")
    conversion = tmp_path / "conversion"
    conversion.mkdir()
    old_prepare(checkpoint, images, conversion / "bridge", tile=8, count=12)
    convert(conversion / "bridge", conversion / "export")
    original_hashes = {
        kind: sha256(conversion / "export" / (kind + ".tflite"))
        for kind in ("fp32", "int8")
    }
    output = tmp_path / "full_review"
    manifest = prepare(checkpoint, images, conversion, output, count=2, device="cpu")
    assert [row["ffhq_id"] for row in manifest["samples"]] == [8, 9]
    assert manifest["held_out_membership_verified"]
    report = review(conversion, output)
    assert report["status"] == "complete"
    for kind in ("fp32", "int8"):
        assert (
            sha256(conversion / "export" / (kind + ".tflite")) == original_hashes[kind]
        )
        with Image.open(output / "local_only/sample_001" / (kind + ".png")) as picture:
            assert picture.size == (1024, 1024)
    assert (
        report["samples"][0]["results"]["fp32"]["correction_max_error_rgb_levels"]
        < 0.0255
    )
    with zipfile.ZipFile(output / "dataset_review.zip") as archive:
        names = archive.namelist()
        assert len(names) == 17
        assert "sample_001/original.png" in names
        assert all(name.endswith((".png", ".json")) for name in names)
        assert str(tmp_path) not in archive.read("report.json").decode()
    with zipfile.ZipFile(output / "metrics_only.zip") as archive:
        assert archive.namelist() == ["report.json"]
    # matching crop coordinates alone are insufficient when dataset pixels change
    Image.new("RGB", (1024, 1024)).save(images / "00008.png")
    with pytest.raises(ValueError, match="saved held-out patches"):
        prepare(
            checkpoint,
            images,
            conversion,
            tmp_path / "wrong_dataset",
            count=1,
            device="cpu",
        )
    assert not (tmp_path / "wrong_dataset").exists()
    # a different checkpoint with identical metadata must not be silently accepted
    changed = torch.load(checkpoint, weights_only=True)
    changed["model_state"]["input.weight"] += 0.1
    torch.save(changed, tmp_path / "different.pt")
    with pytest.raises(ValueError, match="weights differ"):
        prepare(
            tmp_path / "different.pt",
            images,
            conversion,
            tmp_path / "wrong_weights",
            count=1,
        )
