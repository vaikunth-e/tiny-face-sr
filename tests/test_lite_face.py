"""Check integer model selection, quantization, and the viewer's two photo-review paths"""

import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import pytest

from tinysr.common.io import sha256
from tinysr.models import face_lite
from tinysr.models.face_inference import load_predictor, reconstruct
from tinysr.models.registry import library_models


@pytest.fixture
def exported(tmp_path):
    # this synthetic convolution returns centered RGB through an 8x pixel shuffle
    path = tmp_path / "fixture.tflite"
    shutil.copyfile(Path(__file__).parent / "fixtures/face_lite_int8.tflite", path)
    description = {
        "schema": face_lite.SCHEMA, "semantics": face_lite.SEMANTICS,
        "model_sha256": sha256(path), "epoch": 7,
        "model_config": {"architecture": "residual", "channels": 4,
                         "blocks": 1, "scale": 8, "input_size": 128},
    }
    path.with_suffix(".json").write_text(json.dumps(description))
    return path


def require_runtime():
    try:
        import ai_edge_litert.interpreter
    except ImportError:
        try:
            import tflite_runtime.interpreter
        except ImportError:
            pytest.importorskip("tensorflow")


def test_library_includes_integer_models_without_loading_files(tmp_path):
    for name in ("b.pt", "A.tflite", "c.TFLITE", "A.json", "photo.png"):
        (tmp_path / name).write_bytes(b"fixture")
    (tmp_path / "folder.tflite").mkdir()
    assert [p.name for p in library_models(tmp_path)] == ["A.tflite", "b.pt", "c.TFLITE"]


def test_description_rejects_replaced_weights_before_runtime_loading(exported, monkeypatch):
    exported.write_bytes(b"different model")
    monkeypatch.setattr(face_lite, "interpreter", lambda *a, **k: pytest.fail("Runtime should not open changed weights"))
    with pytest.raises(ValueError, match="differs"):
        load_predictor(exported, "auto")


@pytest.mark.parametrize("field,value", [("semantics", "direct_rgb"), ("schema", "unknown")])
def test_description_rejects_another_tensor_contract(exported, field, value):
    path = exported.with_suffix(".json")
    description = json.loads(path.read_text())
    description[field] = value
    path.write_text(json.dumps(description))
    with pytest.raises(ValueError, match="description"):
        load_predictor(exported, "auto")


def test_missing_description_has_an_actionable_error(exported):
    exported.with_suffix(".json").unlink()
    with pytest.raises(ValueError, match="install the export and its model description together"):
        load_predictor(exported, "auto")


def test_missing_runtime_has_an_install_command(exported, monkeypatch):
    def unavailable(*args, **kwargs):
        raise ImportError("fixture runtime unavailable")
    monkeypatch.setattr(face_lite, "interpreter", unavailable)
    with pytest.raises(RuntimeError, match="ai-edge-litert==2.4.1"):
        load_predictor(exported, "auto")


def test_integer_call_preserves_colors_and_handles_all_review_input_sizes(exported):
    require_runtime()
    predict, identity = load_predictor(exported, "auto")
    assert identity["backend"] == "tflite_int8" and identity["scale"] == 8
    for side in (128, 85, 64, 16, 43):
        pixels = (np.arange(side * side * 3).reshape(side, side, 3) % 256).astype(np.uint8)
        correction = predict(Image.fromarray(pixels))
        expected = np.repeat(np.repeat((pixels.astype(np.float32) - 128) / 255, 8, axis=0), 8, axis=1)
        np.testing.assert_allclose(correction, expected, atol=0.000001)
    assert predict.scale == 8


def test_shared_renderer_adds_integer_correction_in_the_existing_units(exported):
    require_runtime()
    predict, _ = load_predictor(exported, "auto")
    photo = Image.new("RGB", (5, 7), (40, 100, 200))
    picture = reconstruct(photo, predict)
    assert picture.size == (40, 56)
    # centered corrections include negative values and use a different output zero point
    np.testing.assert_array_equal(np.asarray(picture)[20, 20], [0, 72, 255])


def test_viewer_restoration_calls_the_integer_loader_for_each_reduction(exported):
    require_runtime()
    from tinysr.camera.alignment import crop_from_rectangle
    from tinysr.evaluation.reconstruction import compare

    predict, identity = load_predictor(exported, "auto")
    source = Image.new("RGB", (256, 256), (24, 48, 64))
    crop = crop_from_rectangle((0, 0, 256, 256))
    for reduction, side in ((2, 128), (3, 85), (4, 64)):
        images, result, _ = compare(source, crop, predict, reduction=reduction)
        assert result["input_side"] == side
        assert result["network_output_side"] == side * 8
        assert images["model"].size == (256, 256)
        assert identity["backend"] == "tflite_int8"


def test_viewer_direct_enlargement_uses_full_input_with_integer_model(exported, tmp_path):
    require_runtime()
    from tinysr.camera.alignment import crop_from_rectangle
    from tinysr.evaluation.campaign_review import selected_review

    source = Image.new("RGB", (128, 128), (20, 40, 60))
    output = tmp_path / "review"
    selected_review(source, crop_from_rectangle((0, 0, 128, 128)), exported,
                    output, "auto", enlarge_only=True)
    folder = output / "local_only/sample_001"
    with Image.open(folder / "native_8x_model.png") as picture:
        assert picture.size == (1024, 1024)
    identity = json.loads((folder / "provenance.json").read_text())["identity"]
    assert identity["backend"] == "tflite_int8"
