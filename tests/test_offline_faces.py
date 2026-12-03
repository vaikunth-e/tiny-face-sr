"""Check matched references, split isolation and the actual compositor path"""

import json
import zipfile

import numpy as np
from PIL import Image
import pytest

from tinysr.common.io import sha256
from tinysr.evaluation import offline_faces as review


def test_reference_uses_original_pixels_at_eight_times_the_frame_offset():
    pixels = np.random.default_rng(2).integers(0, 256, (1024, 1024, 3), dtype=np.uint8)
    original = Image.fromarray(pixels)
    for position in review.POSITIONS.values():
        low, frame, truth = review.frame_pair(original, position)
        x, y = position
        assert frame.size == (320, 240)
        assert truth.size == (2560, 1920)
        assert np.array_equal(
            np.asarray(frame.crop((x, y, x + 128, y + 128))), np.asarray(low)
        )
        assert np.array_equal(
            np.asarray(truth.crop((x * 8, y * 8, (x + 128) * 8, (y + 128) * 8))), pixels
        )
    with pytest.raises(ValueError):
        review.frame_pair(original, (200, 0))


def bundle(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    pixels = np.random.default_rng(1).integers(0, 256, (1024, 1024, 3), dtype=np.uint8)
    path = data / "00001.png"
    Image.fromarray(pixels).save(path)
    row = {"id": 1, "split": "val", "path": path.name, "sha256": sha256(path)}
    (data / "pairs.json").write_text(
        json.dumps({"schema": "tinysr.face_pairs.v1", "rows": [row]})
    )
    return data, row


def test_split_hash_and_path_guards(tmp_path):
    data, row = bundle(tmp_path)
    assert review.select_rows(data, 1) == [row]
    for changed, match in [
        ({**row, "split": "train"}, "Not enough"),
        ({**row, "path": "../outside.png"}, "inside"),
        ({**row, "sha256": "changed"}, "changed"),
    ]:
        (data / "pairs.json").write_text(
            json.dumps({"schema": "tinysr.face_pairs.v1", "rows": [changed]})
        )
        with pytest.raises(ValueError, match=match):
            review.select_rows(data, 1)


def test_zero_correction_actual_pipeline_and_allowlisted_export(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    from tinysr.camera.faces import Face
    import tinysr.camera.faces as faces

    data, _ = bundle(tmp_path)
    monkeypatch.setattr(faces, "verify_detector", lambda _: None)
    calls = []

    def predict(image):
        calls.append(image.size)
        (output / "unrelated_private.txt").write_text("must stay local")
        return np.zeros((1024, 1024, 3), dtype=np.float32)

    monkeypatch.setattr(
        review, "load_predictor", lambda *_: (predict, {"checkpoint_epoch": 57})
    )
    # fixed landmarks exercise the actual sampler and inverse compositor
    face = Face(
        (110, 70, 80, 100),
        ((135, 100), (175, 100), (155, 125), (140, 145), (170, 145)),
        0.99,
    )
    monkeypatch.setattr(review, "detect_faces", lambda *_: [face])
    output = tmp_path / "review"
    review.run(data, "unused.pt", output, count=1)
    result = json.loads((output / "metrics.json").read_text())
    assert result["status"] == "complete"
    assert len(calls) == 3 and set(calls) == {(128, 128)}
    for position in review.POSITIONS:
        base = Image.open(output / f"sample_001_{position}_bicubic.png")
        model = Image.open(output / f"sample_001_{position}_model.png")
        assert np.array_equal(np.asarray(base), np.asarray(model))
    with zipfile.ZipFile(output / "ffhq_review.zip") as z:
        assert "metrics.json" in z.namelist()
        assert "unrelated_private.txt" not in z.namelist()
        assert not any(
            n.endswith(("_bicubic.png", "_model.png", "_reference.png"))
            for n in z.namelist()
        )
        assert all(n == "metrics.json" or n.endswith(".png") for n in z.namelist())
        assert all("/" not in n for n in z.namelist())
    with pytest.raises(FileExistsError):
        review.run(data, "unused.pt", output, count=1)


@pytest.mark.parametrize("kind", ["no_face", "multiple_faces", "invalid_geometry"])
def test_detector_failure_is_not_a_success(tmp_path, monkeypatch, kind):
    import tinysr.camera.faces as faces

    data, _ = bundle(tmp_path)
    monkeypatch.setattr(faces, "verify_detector", lambda _: None)
    monkeypatch.setattr(
        review, "load_predictor", lambda *_: (lambda _: np.zeros((1024, 1024, 3)), {})
    )
    from tinysr.camera.faces import Face

    bad = Face((10, 10, 50, 50), ((20, 20),) * 5, 0.99)
    found = {"no_face": [], "multiple_faces": [bad, bad], "invalid_geometry": [bad]}[
        kind
    ]
    monkeypatch.setattr(review, "detect_faces", lambda *_: found)
    output = tmp_path / "review"
    review.run(data, "unused.pt", output, count=1)
    result = json.loads((output / "metrics.json").read_text())
    assert result["status"] == "partial"
    assert all(r["status"] == kind for r in result["samples"][0]["positions"].values())
    assert not list(output.glob("*_pipeline_sheet.png"))


def test_existing_model_checkpoint_adapter(tmp_path):
    torch = pytest.importorskip("torch")
    from tinysr.models.face_sr import FaceSR

    torch.set_num_threads(1)
    model = FaceSR(4, 1)
    path = tmp_path / "model.pt"
    torch.save(
        {
            "model_config": {"channels": 4, "blocks": 1, "input_size": 128},
            "model_state": model.state_dict(),
            "epoch": 57,
        },
        path,
    )
    predict, identity = review.load_predictor(path, "cpu")
    result = predict(Image.new("RGB", (128, 128), (75, 100, 125)))
    assert result.shape == (1024, 1024, 3)
    assert np.count_nonzero(result) == 0
    assert identity["checkpoint_epoch"] == 57

    # a known normalized residual must become the correct byte-image increment
    with torch.no_grad():
        model.output.bias.fill_(0.02)
    torch.save(
        {
            "model_config": {"channels": 4, "blocks": 1, "input_size": 128},
            "model_state": model.state_dict(),
            "epoch": 57,
        },
        path,
    )
    predict, _ = review.load_predictor(path, "cpu")
    image = Image.new("RGB", (128, 128), (75, 100, 125))
    assert np.allclose(predict(image), 0.02, atol=1e-6)
    assert np.array_equal(
        np.asarray(review.reconstruct(image, predict))[0, 0], [80, 105, 130]
    )


def test_pixel_crop_preserves_size_and_snaps_unrotated_boundaries():
    from tinysr.camera.alignment import FaceCrop, pixel_aligned_crop

    original = FaceCrop((120.2, 99.8), (64.1, 3.4), "estimated")
    crop = pixel_aligned_crop(original)
    assert crop.axis[1] == 0
    assert abs(2 * crop.axis[0] - 2 * np.hypot(*original.axis)) <= 0.5
    assert np.max(np.abs(np.asarray(crop.center) - original.center)) <= 0.5
    assert np.allclose(crop.corners() + 0.5, np.round(crop.corners() + 0.5))


def test_pixel_crop_identity_reads_original_pixels():
    pytest.importorskip("cv2")
    from tinysr.camera.alignment import FaceCrop, pixel_aligned_crop

    image = Image.fromarray(
        np.random.default_rng(3).integers(0, 256, (240, 320, 3), dtype=np.uint8)
    )
    crop = pixel_aligned_crop(FaceCrop((159.7, 119.3), (64, 0), "estimated"))
    actual = crop.sample(image, 128)
    assert np.array_equal(
        np.asarray(actual), np.asarray(image.crop((96, 56, 224, 184)))
    )


@pytest.mark.parametrize("fail_control", [False, True])
def test_crop_comparison_uses_one_detection_and_matched_known_control(
    tmp_path, monkeypatch, fail_control
):
    pytest.importorskip("cv2")
    from tinysr.camera.faces import Face
    import tinysr.camera.faces as faces

    data, _ = bundle(tmp_path)
    monkeypatch.setattr(faces, "verify_detector", lambda _: None)
    detected = []
    predicted = []

    def detector(frame, _):
        detected.append(frame.size)
        return [
            Face(
                (100, 70, 80, 100),
                ((132, 100), (174, 102), (152, 125), (137, 145), (167, 145)),
                0.99,
            )
        ]

    def predict(image):
        predicted.append(np.asarray(image))
        # input-dependent nonzero correction exposes sampling and unit mistakes
        correction = (
            np.asarray(image.resize((1024, 1024)), dtype=np.float32) / 255 * 0.02
        )
        if fail_control and len(predicted) == 4:
            correction += 2 / 255
        return correction

    monkeypatch.setattr(review, "detect_faces", detector)
    monkeypatch.setattr(review, "load_predictor", lambda *_: (predict, {}))
    output = tmp_path / "comparison"
    review.run(data, "unused.pt", output, count=1, crop_comparison=True)
    result = json.loads((output / "metrics.json").read_text())
    assert detected == [(320, 240)] * 2
    assert len(predicted) == 7
    assert result["schema"] == "tinysr.offline_faces.v2"
    assert result["status"] == ("control_failed" if fail_control else "complete")
    for position in review.POSITIONS:
        modes = result["samples"][0]["positions"][position]["modes"]
        assert set(modes) == {"aligned", "pixel", "known_insert"}
        assert modes["pixel"]["crop_axis"][1] == 0
        expected_difference = 2 if fail_control and position == "center" else 0
        assert (
            modes["known_insert"]["max_rgb_difference_from_direct"]
            == expected_difference
        )
        assert modes["known_insert"]["control_passed"] == (expected_difference == 0)
        if expected_difference == 0:
            assert (
                modes["known_insert"]["model"]
                == result["samples"][0]["direct"]["model"]
            )
        assert (output / f"sample_001_{position}_crop_sheet.png").exists()
        assert "model_face_core" in modes["pixel"]
    assert np.array_equal(predicted[0], predicted[3])
    assert np.array_equal(predicted[0], predicted[6])
    with zipfile.ZipFile(output / "ffhq_review.zip") as z:
        assert "sample_001_center_crop_sheet.png" in z.namelist()
        assert "sample_001_center_pixel_model.png" not in z.namelist()
