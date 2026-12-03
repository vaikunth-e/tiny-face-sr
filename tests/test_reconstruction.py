"""Behavioral controls for private photograph reconstruction"""

import json
import zipfile

import numpy as np
from PIL import Image
import pytest

from tinysr.camera.alignment import crop_from_rectangle
from tinysr.evaluation import reconstruction as review


def zero(low):
    return np.zeros((low.height * 8, low.width * 8, 3), np.float32)


def test_reference_uses_exact_pixels():
    array = np.random.default_rng(2).integers(0, 256, (200, 220, 3), dtype=np.uint8)
    source = Image.fromarray(array)
    ref, box = review.reference_crop(source, crop_from_rectangle((20, 24, 139, 139)))
    assert box == (21, 25, 157, 161)
    assert np.array_equal(np.asarray(ref), array[25:161, 21:157])
    images, metrics, _ = review.compare(
        source, crop_from_rectangle((20, 24, 139, 139)), zero, reduction=8
    )
    assert images["input"].size == (17, 17)
    assert images["model"].tobytes() == images["bicubic"].tobytes()
    assert metrics["model"] == metrics["bicubic"]


@pytest.mark.parametrize(
    "box", [(-10, 0, 128, 128), (150, 0, 128, 128), (0, 0, 48, 48)]
)
def test_invalid_reference_rejected(box):
    with pytest.raises(ValueError):
        review.reference_crop(Image.new("RGB", (256, 256)), crop_from_rectangle(box))


def test_correction_units_and_invalid_shape():
    source = Image.new("RGB", (128, 128), (100, 100, 100))
    crop = crop_from_rectangle((0, 0, 128, 128))
    images, _, _ = review.compare(source, crop, lambda low: zero(low) + 10 / 255)
    assert np.asarray(images["model"]).min() == 110
    with pytest.raises(ValueError):
        review.compare(source, crop, lambda _: np.zeros((2, 2, 3)))


def test_output_preservation_and_export(tmp_path):
    destination = tmp_path / "local_only" / "sample_001"
    _, row = review.save_comparison(
        destination,
        Image.new("RGB", (128, 128)),
        crop_from_rectangle((0, 0, 128, 128)),
        zero,
        {"checkpoint_sha256": "private"},
    )
    with pytest.raises(FileExistsError):
        review.save_comparison(destination, None, None, None, None)
    review.export_metrics(
        tmp_path, [{"sample": "sample_001", **row, "source_path": "private"}]
    )
    with zipfile.ZipFile(tmp_path / "metrics_only.zip") as archive:
        assert archive.namelist() == ["metrics.json"]
        text = archive.read("metrics.json").decode()
        assert "private" not in text and "source_box" not in text
        assert json.loads(text)["status"] == "complete"


def test_batch_retains_failures(tmp_path, monkeypatch):
    source = tmp_path / "source.png"
    Image.new("RGB", (128, 128)).save(source)
    monkeypatch.setattr(review, "load_predictor", lambda *a: (zero, {"scale": 8}))
    report = review.run(
        [source, tmp_path / "missing.png"], None, tmp_path / "out", roi=(0, 0, 128, 128)
    )
    assert report["status"] == "partial"
    assert [r["status"] for r in report["samples"]] == ["complete", "failed"]
    assert (tmp_path / "out/local_only/sample_002/error.txt").exists()


def test_real_model_variable_shapes(tmp_path):
    torch = pytest.importorskip("torch")
    from tinysr.models.face_sr import FaceSR
    from tinysr.models.face_inference import load_predictor, reconstruct

    torch.set_num_threads(2)
    model = FaceSR(4, 1)
    checkpoint = tmp_path / "best.pt"
    torch.save(
        {
            "model_config": {"input_size": 128, "channels": 4, "blocks": 1},
            "model_state": model.state_dict(),
            "epoch": 1,
        },
        checkpoint,
    )
    predict, identity = load_predictor(checkpoint, "cpu")
    for side in (8, 17, 32):
        low = Image.new("RGB", (side, side), (90, 100, 110))
        output = reconstruct(low, predict)
        assert output.size == (side * 8, side * 8)
        assert (
            output.tobytes()
            == low.resize(output.size, Image.Resampling.BICUBIC).tobytes()
        )
    assert identity["checkpoint_epoch"] == 1


@pytest.mark.parametrize(
    "reduction,count", [(1.25, 205), (1.5, 171), (2, 128), (3, 85), (4, 64), (8, 32)]
)
def test_reduction_levels_use_matching_inputs_and_outputs(reduction, count):
    source = Image.fromarray(
        np.random.default_rng(3).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    )
    seen = []

    def predict(low):
        seen.append(low.copy())
        return zero(low)

    images, metrics, _ = review.compare(
        source, crop_from_rectangle((0, 0, 256, 256)), predict, reduction=reduction
    )
    assert seen[0].size == images["input"].size == (count, count)
    assert (
        seen[0].tobytes()
        == source.resize((count, count), Image.Resampling.BICUBIC).tobytes()
    )
    assert images["model"].size == images["bicubic"].size == source.size
    expected = seen[0].resize((count * 8, count * 8), Image.Resampling.BICUBIC)
    if expected.size != source.size:
        expected = expected.resize(source.size, Image.Resampling.LANCZOS)
    assert images["model"].tobytes() == expected.tobytes()
    assert metrics["network_output_side"] == count * 8
    assert metrics["actual_reduction"] == 256 / count


def test_default_is_two_and_bad_level_fails():
    images, metrics, _ = review.compare(
        Image.new("RGB", (128, 128)), crop_from_rectangle((0, 0, 128, 128)), zero
    )
    assert images["input"].size == (64, 64)
    assert metrics["requested_reduction"] == 2
    with pytest.raises(ValueError):
        review.input_side(128, 0)
