"""Keep shape estimates, conversion semantics and temporary camera probes honest"""

import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from tinysr.evaluation.deployment import model_cost, prepare, write_report


def test_costs_do_not_allocate_full_images():
    pytest.importorskip("torch")
    c16 = model_cost(
        {"variant": "residual", "channels": 16, "blocks": 2, "scale": 4}, 64
    )
    assert c16["parameters"] == 5904
    assert c16["convolution_macs"] == 23789568
    cfg = {
        "architecture": "residual",
        "channels": 128,
        "blocks": 32,
        "scale": 8,
        "input_size": 128,
    }
    small, large = model_cost(cfg, 16), model_cost(cfg, 128)
    assert large["parameters"] == 11371011
    assert large["convolution_macs"] == 363652448256
    assert large["largest_unfused_int8_conv_output_bytes"] == 128 * 1024**2
    assert large["conservative_context_margin_input_pixels"] == 68
    assert large["tile_interior_side_after_context"] == 0
    assert large["convolution_macs"] == small["convolution_macs"] * 64
    assert large["arena_bytes"] is None and large["camera_seconds"] is None


def test_report_does_not_add_environment_information(tmp_path):
    write_report(tmp_path, {"schema": "test", "parameters": 5})
    with zipfile.ZipFile(tmp_path / "metrics_only.zip") as archive:
        assert json.loads(archive.read("report.json")) == {
            "schema": "test",
            "parameters": 5,
        }


@pytest.mark.parametrize(
    "architecture,scale", [("residual", 3), ("residual", 8), ("dense", 3), ("dense", 8)]
)
def test_nonzero_weight_transfer_matches_torch(architecture, scale):
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorflow")
    from tinysr.models.generative import generator
    from tinysr.conversion.face import tensorflow_core

    torch.set_num_threads(2)
    torch.manual_seed(4)
    cfg = {
        "architecture": architecture,
        "channels": 4,
        "blocks": 1,
        "scale": scale,
        "input_size": 128,
    }
    model = generator(cfg).eval()
    # nonzero output filters expose channel-order and residual-scaling mistakes
    with torch.no_grad():
        model.output.weight.normal_(0, 0.03)
        model.output.bias.normal_(0, 0.01)
    value = np.random.default_rng(3).random((1, 8, 8, 3), dtype=np.float32)
    with torch.inference_mode():
        expected = model(
            torch.from_numpy(value.transpose(0, 3, 1, 2).copy()),
            torch.zeros(1, 3, 8 * scale, 8 * scale),
        )
    core = tensorflow_core(
        cfg, {k: v.numpy() for k, v in model.state_dict().items()}, 8
    )
    actual = core.infer(value).numpy()
    np.testing.assert_allclose(
        actual, expected.permute(0, 2, 3, 1).numpy(), atol=0.00001
    )


@pytest.mark.parametrize(
    "architecture,scale", [("residual", 3), ("residual", 8), ("dense", 3), ("dense", 8)]
)
def test_real_full_integer_conversion(tmp_path, architecture, scale):
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorflow")
    from PIL import Image
    from tinysr.models.generative import generator
    from tinysr.conversion.face import convert

    torch.set_num_threads(2)
    cfg = {
        "architecture": architecture,
        "channels": 4,
        "blocks": 1,
        "scale": scale,
        "input_size": 128,
    }
    model = generator(cfg).eval()
    with torch.no_grad():
        model.output.weight.normal_(0, 0.01)
    checkpoint = tmp_path / "source.pt"
    torch.save(
        {
            "model_config": cfg,
            "model_state": model.state_dict(),
            "weight_selection": "ema",
            "epoch": 17,
            "step": 170000,
            "objective": "gan",
        },
        checkpoint,
    )
    photos = tmp_path / "private_photos"
    photos.mkdir()
    rng = np.random.default_rng(7)
    for i in range(12):
        Image.fromarray(rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)).save(
            photos / f"{i:03}.png"
        )
    bridge = tmp_path / "bridge"
    prepared = prepare(checkpoint, photos, bridge, tile=8, count=12)
    assert prepared["calibration_count"] == 8 and prepared["evaluation_count"] == 4
    report = convert(bridge, tmp_path / "converted")
    assert report["models"]["int8"]["strict_no_float_tensors"]
    assert report["models"]["int8"]["bytes"] < report["models"]["fp32"]["bytes"]
    assert "GATHER" not in report["models"]["int8"]["operators"]
    assert report["float_parity_max_absolute_error"] < 0.0001
    with zipfile.ZipFile(tmp_path / "converted/metrics_only.zip") as z:
        text = z.read("report.json").decode()
        assert "private_photos" not in text and str(tmp_path) not in text
    with pytest.raises(FileExistsError):
        prepare(checkpoint, photos, bridge, tile=8, count=12)


def test_camera_script_reads_verified_weights_and_reports_without_file_writes(
    tmp_path, monkeypatch, capsys
):
    import binascii
    import gc
    import hashlib
    from importlib.resources import files
    import sys
    import time
    import types

    model_file = tmp_path / "model.tflite"
    model_file.write_bytes(b"unchanged-test-model")
    calls = []

    class Model:
        def __init__(self, path, load_to_fb):
            assert path == str(model_file) and load_to_fb is True
            self.len, self.ram = 20, 395000
            self.input_shape = [(1, 64, 64, 3)]
            self.output_shape = [(1, 256, 256, 3)]
            self.input_dtype = ["b"]

        def predict(self, inputs, callback):
            data = bytearray(64 * 64 * 3)
            inputs[0](data, self.input_shape[0], "b")
            assert data[:3] == bytes([0, 1, 2])
            assert callback(self, None, None) is None
            calls.append(1)

    monkeypatch.setitem(sys.modules, "ml", types.SimpleNamespace(Model=Model))
    monkeypatch.setitem(sys.modules, "ujson", json)
    monkeypatch.setitem(sys.modules, "uhashlib", hashlib)
    monkeypatch.setitem(sys.modules, "ubinascii", binascii)
    # provide the camera filesystem API even when the host is Windows
    import os

    monkeypatch.setattr(
        os,
        "statvfs",
        lambda path: (4096, 4096, 1024, 512, 512, 0, 0, 0, 0, 255),
        raising=False,
    )
    monkeypatch.setattr(gc, "mem_free", lambda: 123, raising=False)
    monkeypatch.setattr(gc, "mem_alloc", lambda: 456, raising=False)
    monkeypatch.setattr(time, "ticks_ms", lambda: 1, raising=False)
    monkeypatch.setattr(time, "ticks_diff", lambda a, b: a - b, raising=False)
    script = files("tinysr.device.openmv").joinpath("deployment_probe.py").read_text()
    script = script.replace("__MODEL_PATH__", repr(str(model_file)))
    script = script.replace(
        "__EXPECTED_HASH__", repr(hashlib.sha256(model_file.read_bytes()).hexdigest())
    )
    script = script.replace("__RUN_ID__", repr("test-only"))
    namespace = {}
    exec(compile(script, "<temporary-probe>", "exec"), namespace)
    report = namespace["report"]
    assert report["status"] == "complete"
    assert report["expected_weights_match"] is True
    assert report["total_peak_ram_bytes"] is None
    assert len(calls) == 4
    assert model_file.read_bytes() == b"unchanged-test-model"
    text = json.dumps(report)
    assert str(tmp_path) not in text and "image_pixels" not in text
