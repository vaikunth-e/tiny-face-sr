"""Reference contracts, RGB reconstruction, failure receipts and export privacy"""

import json, zipfile
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from tinysr.common.io import sha256, write_json
from tinysr.models.references import REFERENCES, checked_weights, ReferenceRGB
from tinysr.evaluation.references import (
    compose_rgb,
    freeze_one,
    compare_references,
    results_package,
    preflight,
)


def test_default_rrdb_checkpoint_layout():
    from tinysr.models.rrdb import RRDBNet

    model = RRDBNet(num_in_ch=3, num_out_ch=3)
    assert len(model.state_dict()) == 702
    assert sum(p.numel() for p in model.parameters()) == 16697987
    with pytest.raises(ValueError):
        RRDBNet(3, 3, scale=2)


def test_direct_rgb_is_not_added_as_a_residual():
    base = Image.new("RGB", (1280, 960), (100, 100, 100))
    prediction = np.full((960, 1280, 3), 140, np.uint8)
    out = compose_rgb(base, prediction, (100, 60, 32, 32))
    assert out.getpixel((420, 260)) == (140, 140, 140)
    assert out.getpixel((400, 240)) == (100, 100, 100)
    assert out.getpixel((0, 0)) == (100, 100, 100)
    bad = prediction.astype(float)
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        compose_rgb(base, bad, (100, 60, 32, 32))


def test_ema_selection_and_strict_rgb_adapter(tmp_path, monkeypatch):
    import torch
    import tinysr.models.rrdb as rrdb

    cls = rrdb.RRDBNet

    def small(**kwargs):
        return cls(3, 3, num_feat=4, num_block=1, num_grow_ch=2)

    monkeypatch.setattr(rrdb, "RRDBNet", small)
    model = small()
    path = tmp_path / "RealESRGAN_x4plus.pth"
    torch.save({"params": {}, "params_ema": model.state_dict()}, path)
    write_json(
        tmp_path / "RealESRGAN_x4plus.json",
        {"source_url": REFERENCES["RealESRGAN_x4plus"]["url"], "sha256": sha256(path)},
    )
    assert checked_weights(path)[1] == "params_ema"
    adapter = ReferenceRGB("RealESRGAN_x4plus", tmp_path, "cpu")
    rgb, stats = adapter.predict(Image.new("RGB", (8, 8)))
    assert rgb.shape == (32, 32, 3) and rgb.dtype == np.uint8 and stats["wall_ms"] >= 0
    assert stats["peak_cuda_allocated_bytes"] is None
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="identity"):
        ReferenceRGB("RealESRGAN_x4plus", tmp_path, "cpu")


def test_preflight_failure_still_records_sanitized_results(tmp_path, monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError):
        preflight(tmp_path / "preflight.json", "cuda")
    with zipfile.ZipFile(tmp_path / "preflight.zip") as z:
        report = json.loads(z.read("preflight.json"))
        assert report["status"] == "failed"
        assert "error_local" not in report and "device_name" not in report


def test_reference_package_filters_private_fields(tmp_path):
    write_json(
        tmp_path / "comparison.json",
        {
            "status": "failed",
            "failure_stage": "validation",
            "scene_count": 0,
            "error": "PRIVATE_MARKER",
            "environment": "PRIVATE_MARKER",
            "source_sha256": "PRIVATE_MARKER",
            "rows": [
                {
                    "model": "RealESRNet_x4plus",
                    "scene_index": 1,
                    "wall_ms": 25,
                    "input_path": "PRIVATE_MARKER",
                }
            ],
            "models": {
                "RealESRNet_x4plus": {
                    "file_bytes": 100,
                    "source_path": "PRIVATE_MARKER",
                }
            },
        },
    )
    with zipfile.ZipFile(results_package(tmp_path)) as z:
        assert z.namelist() == ["metrics.json"]
        assert b"PRIVATE_MARKER" not in z.read("metrics.json")
        assert json.loads(z.read("metrics.json"))["failure_stage"] == "validation"


def test_reference_workflow_with_generated_images(tmp_path, monkeypatch):
    import tinysr.evaluation.references as pipeline

    class Witness:
        def __init__(self, name, cache, device, precision):
            self.metadata = {
                "parameters": 1,
                "semantics": "direct_rgb",
                "precision": "fp32",
            }

        def predict(self, source):
            return np.full((960, 1280, 3), 130, np.uint8), {
                "wall_ms": 1,
                "peak_cuda_allocated_bytes": None,
            }

    monkeypatch.setattr(pipeline, "ReferenceRGB", Witness)
    Image.new("RGB", (320, 240), (100, 110, 120)).save(tmp_path / "source.png")
    scenes = freeze_one(
        tmp_path / "source.png", (110, 50, 140, 140), tmp_path / "scenes.json"
    )
    output = tmp_path / "run"
    report = compare_references(scenes, tmp_path / "cache", output, "cpu")
    assert report["status"] == "inference_complete_review_pending"
    assert len(report["rows"]) == 3
    local = output / "local_only"
    assert len(list((local / "scene_001").glob("pair_*.png"))) == 6
    from tinysr.evaluation.review import summarize_review

    assert summarize_review(output)["pending_rows"] == 6
    results_package(output)
    with zipfile.ZipFile(output / "metrics_only.zip") as z:
        data = json.loads(z.read("metrics.json"))
        assert len(data["models"]) == 3 and data["review"]["pending_rows"] == 6
        assert sha256(tmp_path / "source.png").encode() not in z.read("metrics.json")


def test_missing_scene_still_produces_failure_package(tmp_path):
    with pytest.raises(FileNotFoundError):
        compare_references(
            tmp_path / "missing.json", tmp_path / "cache", tmp_path / "run", "cpu"
        )
    assert (tmp_path / "run/metrics_only.zip").exists()


def test_reference_pairs_are_exported(tmp_path):
    from tinysr.evaluation.export import public_report

    result = public_report(
        {
            "scene_count": 1,
            "status": "complete",
            "pairs": [
                {
                    "first": "C16",
                    "second": "RealESRNet_x4plus",
                    "ratings": 1,
                    "first_wins": 0,
                    "ties": 1,
                    "second_wins": 0,
                    "artifacts": {"C16": 0, "RealESRNet_x4plus": 0},
                }
            ],
        }
    )
    assert len(result["pairs"]) == 1


def test_atomic_official_download_and_cached_identity(tmp_path, monkeypatch):
    import io, torch
    import tinysr.models.references as acquisition

    name = "RealESRNet_x4plus"
    monkeypatch.setattr(acquisition, "REFERENCES", {name: REFERENCES[name]})
    buffer = io.BytesIO()
    torch.save({"params": {str(i): torch.zeros(1) for i in range(702)}}, buffer)
    content = buffer.getvalue()

    class Response(io.BytesIO):
        headers = {"Content-Length": str(len(content))}

    monkeypatch.setattr(
        acquisition.urllib.request,
        "urlopen",
        lambda request, timeout: Response(content),
    )
    result = acquisition.fetch(tmp_path)
    assert result[name]["state_key"] == "params"
    assert not list(tmp_path.glob("*.part"))
    assert acquisition.fetch(tmp_path) == result
    (tmp_path / (name + ".pth")).write_bytes(b"changed")
    with pytest.raises(ValueError, match="identity"):
        acquisition.fetch(tmp_path)


def test_failed_download_never_publishes_partial_checkpoint(tmp_path, monkeypatch):
    import io
    import tinysr.models.references as acquisition

    name = "RealESRNet_x4plus"
    monkeypatch.setattr(acquisition, "REFERENCES", {name: REFERENCES[name]})

    class Response(io.BytesIO):
        headers = {"Content-Length": "1000"}

    monkeypatch.setattr(
        acquisition.urllib.request,
        "urlopen",
        lambda request, timeout: Response(b"short"),
    )
    with pytest.raises(ValueError, match="Incomplete"):
        acquisition.fetch(tmp_path)
    assert not list(tmp_path.iterdir())


def test_nested_review_metadata_cannot_escape_allowlist():
    from tinysr.evaluation.export import public_report

    raw = {
        "scene_count": 1,
        "pairs": [
            {
                "first": "C16",
                "second": "RealESRGAN_x4plus",
                "ratings": "PRIVATE_MARKER",
                "artifacts": {"C16": 0, "PRIVATE_MARKER": "private"},
            }
        ],
    }
    assert "PRIVATE_MARKER" not in json.dumps(public_report(raw))
