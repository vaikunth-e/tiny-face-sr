"""Behavioral coverage for resumption, matched comparisons and private exports"""

import csv
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tinysr.common.io import sha256, write_json
from tinysr.evaluation.references import freeze_one, results_package
from tinysr.evaluation.quality_screen import (
    initialize,
    run_screen,
    prepare_review,
    export_package,
)
from tinysr.models.quality import CANDIDATES, HAT_FOLDER, HatRGB


def scene(tmp_path):
    source = tmp_path / "PRIVATE_MARKER.png"
    Image.new("RGB", (320, 240), (80, 90, 100)).save(source)
    return freeze_one(source, (110, 50, 140, 140), tmp_path / "scenes.json")


def witness(monkeypatch):
    import tinysr.evaluation.quality_screen as screen

    class Adapter:
        calls = []

        def __init__(self, name, *args):
            self.name = name
            self.metadata = {"checkpoint_sha256": "a" * 64, "precision": "fp32"}

        def predict(self, source):
            self.calls.append(self.name)
            return np.full((960, 1280, 3), 155, np.uint8), {"wall_ms": 1.5}

    monkeypatch.setattr(screen, "ReferenceRGB", Adapter)
    monkeypatch.setattr(screen, "HatRGB", Adapter)
    return Adapter


def public(folder):
    with zipfile.ZipFile(folder / "metrics_only.zip") as archive:
        assert archive.namelist() == ["metrics.json"]
        return json.loads(archive.read("metrics.json"))


def test_resume_preserves_completed_candidate_and_rejects_source_mutation(
    tmp_path, monkeypatch
):
    adapter = witness(monkeypatch)
    output = tmp_path / "run"
    initialize(scene(tmp_path), output)
    run_screen(output, tmp_path, tmp_path, "cpu", ["HAT_L_SRx4_ImageNet"])
    prediction = output / "local_only/scene_001/HAT_L_SRx4_ImageNet.png"
    digest = sha256(prediction)
    run_screen(output, tmp_path, tmp_path, "cpu", ["HAT_L_SRx4_ImageNet"])
    assert adapter.calls == ["HAT_L_SRx4_ImageNet"]
    assert sha256(prediction) == digest
    Image.new("RGB", (320, 240), "white").save(tmp_path / "PRIVATE_MARKER.png")
    with pytest.raises(ValueError, match="changed"):
        run_screen(output, tmp_path, tmp_path, "cpu", ["Real_HAT_GAN_SRx4"])
    assert not (output / "screen.lock").exists()


def test_failure_package_and_retry_keep_attempts(tmp_path, monkeypatch):
    witness(monkeypatch)
    output = tmp_path / "run"
    initialize(scene(tmp_path), output)
    result = run_screen(output, tmp_path, tmp_path, "cpu", ["CodeFormer_w05"])
    assert result["candidates"]["CodeFormer_w05"] == "failed"
    run_screen(output, tmp_path, tmp_path, "cpu", ["CodeFormer_w05"])
    assert len(list((output / "local_only/attempts/CodeFormer_w05").iterdir())) == 2
    assert "PRIVATE_MARKER" not in json.dumps(public(output))


def test_three_criteria_and_partial_candidate_set_are_explicit(tmp_path, monkeypatch):
    witness(monkeypatch)
    output = tmp_path / "run"
    initialize(scene(tmp_path), output)
    run_screen(
        output, tmp_path, tmp_path, "cpu", ["HAT_L_SRx4_ImageNet", "Real_HAT_GAN_SRx4"]
    )
    with pytest.raises(ValueError, match="--available"):
        prepare_review(output)
    assert prepare_review(output, available=True)["pending_rows"] == 3
    with pytest.raises(ValueError, match="frozen"):
        run_screen(output, tmp_path, tmp_path, "cpu", ["RealESRGAN_x4plus"])
    csv_path = output / "local_only/review.csv"
    with csv_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row.update(
            rater_id="r1",
            preference="A",
            fine_detail_preference="B",
            source_consistency_preference="tie",
            objectionable_artifact_A="no",
            objectionable_artifact_B="no",
        )
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = prepare_review(output)
    assert report["status"] == "complete"
    assert public(output)["status"] == "review_complete"
    assert len(public(output)["review"]["criteria"]) == 2
    overall = report["pairs"][0]
    detail = report["criteria"]["fine_detail_preference"]["pairs"][0]
    assert overall["first_wins"] == detail["second_wins"]
    assert (output / "local_only/scene_001/source_nearest.png").exists()


def test_incomplete_detail_cannot_become_completed_review(tmp_path, monkeypatch):
    witness(monkeypatch)
    output = tmp_path / "run"
    initialize(scene(tmp_path), output)
    run_screen(output, tmp_path, tmp_path, "cpu", ["RealESRGAN_x4plus"])
    prepare_review(output, available=True)
    path = output / "local_only/review.csv"
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows[0].update(
        rater_id="r1",
        preference="A",
        objectionable_artifact_A="no",
        objectionable_artifact_B="no",
    )
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = prepare_review(output)
    assert report["pending_rows"] == 0
    assert report["status"] == "partial"
    assert public(output)["status"] == "review_pending"


def test_reuse_matches_original_source_roi_and_background(tmp_path):
    manifest = scene(tmp_path)
    prior = tmp_path / "prior"
    initialize(manifest, prior)
    data = json.loads((prior / "comparison.json").read_text())
    data["models"]["RealESRGAN_x4plus"] = {"checkpoint_sha256": "a" * 64}
    write_json(prior / "comparison.json", data)
    Image.new("RGB", (1280, 960), (160, 160, 160)).save(
        prior / "local_only/scene_001/RealESRGAN_x4plus_whole_frame.png"
    )
    output = tmp_path / "new"
    initialize(manifest, output, reuse=prior)
    assert public(output)["candidates"]["RealESRGAN_x4plus"] == "complete"
    Image.new("RGB", (1280, 960), "black").save(
        prior / "local_only/scene_001/bicubic.png"
    )
    with pytest.raises(ValueError, match="background"):
        initialize(manifest, tmp_path / "mismatch", reuse=prior)


def test_privacy_allowlist_rejects_nested_strings_and_nonfinite_values(tmp_path):
    output = tmp_path / "run"
    initialize(scene(tmp_path), output)
    path = output / "comparison.json"
    report = json.loads(path.read_text())
    report.update(status="PRIVATE_MARKER", error="PRIVATE_MARKER")
    report["rows"] = [
        {
            "model": "HAT_L_SRx4_ImageNet",
            "wall_ms": "PRIVATE_MARKER",
            "path": "PRIVATE_MARKER",
        }
    ]
    report["models"] = {
        "HAT_L_SRx4_ImageNet": {
            "checkpoint_sha256": "PRIVATE_MARKER",
            "path": "PRIVATE_MARKER",
        }
    }
    write_json(path, report)
    export_package(output)
    assert "PRIVATE_MARKER" not in json.dumps(public(output))
    assert public(output)["status"] == "unknown"


def test_previous_reference_export_reflects_completed_review(tmp_path):
    write_json(
        tmp_path / "comparison.json", {"status": "inference_complete_review_pending"}
    )
    write_json(
        tmp_path / "review_summary.json", {"status": "complete", "pending_rows": 0}
    )
    results_package(tmp_path)
    assert public(tmp_path)["status"] == "review_complete"


def test_small_real_hat_descriptor_forward_and_checkpoint_identity(tmp_path):
    import torch
    pytest.importorskip("spandrel")
    from spandrel.architectures.HAT.__arch.HAT import HAT

    network = HAT(
        img_size=16,
        embed_dim=30,
        depths=(1,),
        num_heads=(3,),
        window_size=4,
        upscale=4,
        mlp_ratio=2,
        drop_path_rate=0,
    )
    file = tmp_path / CANDIDATES["HAT_L_SRx4_ImageNet"]["file"]
    torch.save({"params_ema": network.state_dict()}, file)
    write_json(
        tmp_path / "HAT_L_SRx4_ImageNet.json",
        {"sha256": sha256(file), "source_url": HAT_FOLDER},
    )
    adapter = HatRGB("HAT_L_SRx4_ImageNet", tmp_path, "cpu")
    rgb, stats = adapter.predict(Image.new("RGB", (19, 17), (80, 90, 100)))
    assert rgb.shape == (68, 76, 3)
    assert stats["wall_ms"] > 0
    file.write_bytes(b"changed")
    with pytest.raises(ValueError, match="identity|receipt"):
        HatRGB("HAT_L_SRx4_ImageNet", tmp_path, "cpu")


def test_validation_control_excludes_test_members_and_exports_only_scores(
    tmp_path, monkeypatch
):
    from tinysr.evaluation.quality_control import prepare_control

    witness(monkeypatch)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    Image.new("RGB", (600, 600), (90, 100, 110)).save(inputs / "00002.png")
    manifest = tmp_path / "membership.json"
    write_json(
        manifest,
        {
            "pairs": [
                {"id": 1, "split": "train"},
                {"id": 2, "split": "val"},
                {"id": 3, "split": "test"},
            ]
        },
    )
    output = prepare_control(inputs, manifest, tmp_path / "control", count=1)
    run_screen(output, tmp_path, tmp_path, "cpu", ["HAT_L_SRx4_ImageNet"])
    scores = public(output)["synthetic_validation"]
    assert scores["scope"] == "synthetic_validation_interior_face"
    assert len(scores["rows"]) == 2
    assert scores["camera_hr_ground_truth"] is False
    assert "PRIVATE_MARKER" not in json.dumps(public(output))
    Image.new("RGB", (256, 256)).save(inputs / "00002.png")
    with pytest.raises(ValueError, match="at least 560"):
        prepare_control(inputs, manifest, tmp_path / "small_control", count=1)


def test_lock_blocks_parallel_mutation(tmp_path):
    output = tmp_path / "run"
    initialize(scene(tmp_path), output)
    (output / "screen.lock").write_text("active")
    with pytest.raises(FileExistsError):
        prepare_review(output, available=True)


def test_fixed_hat_acquisition_keeps_receipts_when_later_download_fails(
    tmp_path, monkeypatch
):
    import torch
    gdown = pytest.importorskip("gdown")
    from tinysr.models.quality import fetch_hats

    failed = [True]
    calls = []

    def download(id, output, quiet):
        calls.append(id)
        if id == CANDIDATES["Real_HAT_GAN_SRx4_sharper"]["drive_id"] and failed[0]:
            raise OSError("network witness")
        torch.save({"params_ema": {"w": torch.zeros(1)}}, output)
        return output

    monkeypatch.setattr(gdown, "download", download)
    with pytest.raises(OSError):
        fetch_hats(tmp_path)
    assert (tmp_path / "HAT_L_SRx4_ImageNet.json").exists()
    assert not list(tmp_path.glob("*.part"))
    failed[0] = False
    assert len(fetch_hats(tmp_path)) == 3
    assert len(calls) == 4


def test_external_setup_download_rejects_partial_and_wrong_cache_provenance(
    tmp_path, monkeypatch
):
    import io
    from tinysr.models import quality_setup

    class Response(io.BytesIO):
        headers = {"Content-Length": "100"}

    monkeypatch.setattr(
        quality_setup.urllib.request, "urlopen", lambda *a, **kw: Response(b"short")
    )
    target = tmp_path / "weights.pth"
    with pytest.raises(ValueError, match="Incomplete"):
        quality_setup._download("https://example.invalid/model", target)
    assert not target.exists()
    assert not list(tmp_path.glob("*.part"))
    target.write_bytes(b"weights")
    write_json(
        target.with_suffix(".pth.receipt.json"),
        {"sha256": sha256(target), "source_url": "https://example.invalid/other"},
    )
    with pytest.raises(ValueError, match="identity"):
        quality_setup._download("https://example.invalid/model", target)


def test_external_process_protocol_retains_identity_and_scoped_metrics(
    tmp_path, monkeypatch
):
    import tinysr.evaluation.quality_screen as screen
    from tinysr.models.quality import EXTERNALS

    root = tmp_path / "upstream"
    (root / "weights/facelib").mkdir(parents=True)
    (root / "weights/facelib/parser.pth").write_bytes(b"auxiliary")
    checkpoint = tmp_path / "model.pth"
    checkpoint.write_bytes(b"restoration weights")
    source = tmp_path / "source.png"
    Image.new("RGB", (320, 240)).save(source)
    attempt = tmp_path / "attempt"
    attempt.mkdir()
    monkeypatch.setattr(
        screen.subprocess,
        "check_output",
        lambda command, **kw: EXTERNALS["codeformer"][1] if "HEAD" in command else "",
    )

    def process(command, **kwargs):
        assert kwargs["check"] is True
        request = json.loads(Path(command[2]).read_text())
        assert request["revision"] == EXTERNALS["codeformer"][1]
        assert request["roi"] == [110, 50, 140, 140]
        Image.new("RGB", (1280, 960), "gray").save(request["prediction"])
        write_json(request["stats"], {"parameters": 123, "wall_ms": 2})

    monkeypatch.setattr(screen.subprocess, "run", process)
    config = {
        "codeformer": {
            "root": str(root),
            "python": str(tmp_path / "python"),
            "checkpoint": str(checkpoint),
        }
    }
    rgb, stats, meta = screen._external(
        "CodeFormer_w05", config, source, [110, 50, 140, 140], attempt
    )
    assert rgb.shape == (960, 1280, 3)
    assert meta["parameters"] == 123
    assert meta["checkpoint_sha256"] == sha256(checkpoint)
    assert stats["wall_ms"] == 2 and stats["process_wall_ms"] >= 0
    assert "parameters" not in stats
    assert (attempt / "command.json").exists()
