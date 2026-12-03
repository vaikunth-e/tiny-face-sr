"""Reference contracts, RGB reconstruction, failure receipts and export privacy"""

import json, zipfile
import numpy as np
import pytest
from PIL import Image
from tinysr.common.io import sha256, write_json
from tinysr.models.references import REFERENCES, checked_weights, ReferenceRGB
from tinysr.evaluation.references import (
    compose_rgb,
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


def test_reference_pairs_are_exported(tmp_path):
    from tinysr.evaluation.export import public_report

    result = public_report(
        {
            "scene_count": 1,
            "status": "complete",
            "pairs": [
                {
                    "first": "C16",
                    "second": "RealESRGAN_x4plus",
                    "ratings": 1,
                    "first_wins": 0,
                    "ties": 1,
                    "second_wins": 0,
                    "artifacts": {"C16": 0, "RealESRGAN_x4plus": 0},
                }
            ],
        }
    )
    assert len(result["pairs"]) == 1


def test_atomic_official_download_and_cached_identity(tmp_path, monkeypatch):
    import io, torch
    import tinysr.models.references as acquisition

    name = "RealESRGAN_x4plus"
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

    name = "RealESRGAN_x4plus"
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
