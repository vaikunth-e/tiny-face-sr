"""Numerical export and restart checks for the quality comparison"""

import json
import shutil
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from tinysr.common.io import sha256, write_json
from tinysr.models.generative import generator
from tinysr.models.quality_quantization import QuantizedStudent
from tinysr.training import quality_study as study
from torch import nn


@pytest.fixture(autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_teacher_gate_requires_both_modes_and_same_ground_truth_guard():
    baseline = {
        "direct_lpips": 0.2,
        "two_step_lpips": 0.3,
        "direct_l1": 0.1,
        "two_step_l1": 0.2,
    }
    bad = {**baseline, "direct_lpips": 0.1, "two_step_lpips": 0.31}
    good = {**baseline, "direct_lpips": 0.15, "two_step_lpips": 0.25}
    rows = [{"metrics": x, "id": i} for i, x in enumerate((baseline, bad, good))]
    assert study.choose_teacher(rows)["id"] == 2
    assert study.choose_teacher(rows[:2]) is None
    rows[2]["metrics"]["direct_l1"] = 0.2
    assert study.choose_teacher(rows) is None


@pytest.mark.parametrize("scale", [3, 8])
def test_fake_quant_graph_has_gradients_and_float_topology_parity(scale):
    torch.manual_seed(42)
    cfg = {
        "architecture": "residual",
        "channels": 4,
        "blocks": 2,
        "scale": scale,
        "input_size": 8,
    }
    model = generator(cfg)
    nn.init.normal_(model.output.weight, std=0.01)
    active = QuantizedStudent(model, cfg)
    low = torch.rand(1, 3, 8, 8)
    base = torch.rand(1, 3, 8 * scale, 8 * scale)
    active.configure(True, False)
    torch.testing.assert_close(active(low, base), model(low, base), atol=0, rtol=0)
    active.configure(False)
    loss = active(low, base).square().mean()
    loss.backward()
    assert model.output.weight.grad.abs().sum() > 0
    before = deepcopy(active.state_dict())
    active(low * 0.5, base)
    for name, value in active.state_dict().items():
        torch.testing.assert_close(value, before[name], atol=0, rtol=0)


@pytest.mark.parametrize("scale", [3, 8])
def test_qat_tensorflow_transfer_and_strict_int8_export(tmp_path, scale, monkeypatch):
    pytest.importorskip("tensorflow")
    from tinysr.conversion.quality_export import convert

    torch.manual_seed(17)
    cfg = {
        "architecture": "residual",
        "channels": 4,
        "blocks": 1,
        "scale": scale,
        "input_size": 8,
    }
    model = generator(cfg)
    nn.init.normal_(model.output.weight, std=0.01)
    active = QuantizedStudent(model, cfg)
    low = torch.rand(3, 3, 8, 8)
    active.correction(low)
    active.configure(False)
    expected = active.correction(low).detach().permute(0, 2, 3, 1).numpy()
    arrays = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    bridge = tmp_path / "bridge"
    bridge.mkdir()
    images = low.permute(0, 2, 3, 1).numpy()
    np.savez(
        bridge / "bridge.npz",
        **arrays,
        calibration=images,
        evaluation=images,
        reference=expected,
    )
    write_json(
        bridge / "bridge.json",
        {
            "arm": "qat",
            "model_config": cfg,
            "tile": 8,
            "qat_ranges": active.export_ranges(),
        },
    )
    report = convert(bridge, tmp_path / "export")
    assert report["strict_int8"]
    assert report["training_to_tensorflow_max_error"] < 0.0001
    assert report["input"][0]["shape"] == [1, 8, 8, 3]
    assert report["output"][0]["shape"] == [1, 8 * scale, 8 * scale, 3]

    from tinysr.evaluation import quality_integer

    class Validation:
        def __len__(self):
            return 2

        def __getitem__(self, key):
            # a larger whole-image input exercises graph resizing instead of tile stitching
            value = torch.full((3, 16, 16), 0.25)
            base = torch.full((3, 16 * scale, 16 * scale), 0.25)
            return value, base, base + 0.01

    write_json(tmp_path / "study.json", {})
    monkeypatch.setattr(
        quality_integer,
        "read_study",
        lambda _: {
            "model": {**cfg, "input_size": 16},
            "vgg": str(tmp_path / "vgg.pth"),
        },
    )
    monkeypatch.setattr(quality_integer, "datasets", lambda _: (None, Validation()))
    monkeypatch.setattr(quality_integer, "AlexLPIPS", Metric)
    models = [
        f"{name}={tmp_path / 'export/int8.tflite'}"
        for name in ("accepted", *study.ARMS)
    ]
    reviewed = quality_integer.evaluate(
        tmp_path, models, tmp_path / "integer_review", count=1
    )
    assert not reviewed["complete_validation_set"]
    assert len(reviewed["summary"]) == 10

    def unexpected(*_):
        raise AssertionError("Completed integer predictions were recomputed")

    monkeypatch.setattr(quality_integer, "invoke", unexpected)
    assert (
        quality_integer.evaluate(tmp_path, models, tmp_path / "integer_review", count=1)
        == reviewed
    )


class Features(nn.Module):
    def __init__(self, *_):
        super().__init__()

    def distance(self, left, right):
        return (left - right).abs().mean()


class Metric(Features):
    def forward(self, left, right):
        return (left - right).square().mean()


def fixture_study(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    rows, audited = [], []
    for index in range(6):
        path = data / f"{index}.png"
        Image.fromarray(
            np.random.default_rng(index).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        ).save(path)
        rows.append(
            {"id": index, "path": path.name, "split": "train" if index < 4 else "val"}
        )
        audited.append(
            {
                "path": path.name,
                "bytes": path.stat().st_size,
                "mtime_ns": path.stat().st_mtime_ns,
            }
        )
    write_json(data / "pairs.json", {"rows": rows})
    audit = tmp_path / "audit.json"
    write_json(
        audit,
        {
            "schema": "tinysr.campaign_audit.v1",
            "data": str(data),
            "pairs_sha256": sha256(data / "pairs.json"),
            "files": audited,
        },
    )
    cfg = {
        "architecture": "residual",
        "channels": 4,
        "blocks": 1,
        "scale": 3,
        "input_size": 16,
    }
    model = generator(cfg)
    checkpoint = tmp_path / "student.pt"
    torch.save({"model_config": cfg, "model_state": model.state_dict()}, checkpoint)
    vgg = tmp_path / "vgg.pth"
    vgg.write_bytes(b"test feature placeholder")
    root = tmp_path / "study"
    root.mkdir()
    write_json(
        root / "study.json",
        {
            "schema": "tinysr.quality_study.v1",
            "student": {"path": str(checkpoint), "sha256": sha256(checkpoint)},
            "candidates": [],
            "model": cfg,
            "data": str(data),
            "audit": str(audit),
            "vgg": str(vgg),
            "updates": 3,
            "seed": 42,
            "batch_size": 2,
            "micro_batch": 1,
            "workers": 0,
            "learning_rate": 1e-5,
            "distillation_weight": 0.2,
            "pixel_weight": 1.0,
            "perceptual_weight": 1.0,
            "adversarial_weight": 0.1,
            "validate_every": 2,
            "checkpoint_every": 1,
            "observer_freeze": 1,
        },
    )
    write_json(
        root / "teacher.json",
        {
            "study_sha256": sha256(root / "study.json"),
            "selected": {"path": str(checkpoint), "sha256": sha256(checkpoint)},
        },
    )
    return root


@pytest.mark.parametrize("arm", study.ARMS)
def test_complete_update_pause_resume_matches_uninterrupted_training(tmp_path, arm):
    root = fixture_study(tmp_path)
    other = tmp_path / "uninterrupted"
    other.mkdir()
    for name in ("study.json", "teacher.json"):
        shutil.copyfile(root / name, other / name)
    options = {"device": "cpu", "features_factory": Features, "metric_factory": Metric}
    assert study.train(root, arm, stop_after=1, **options) == 75
    paused = torch.load(root / "runs" / arm / "last.pt", weights_only=True)
    assert paused["state"]["step"] == 1
    assert study.train(root, arm, **options) == 0
    assert study.train(other, arm, **options) == 0
    resumed = torch.load(root / "runs" / arm / "last.pt", weights_only=True)
    uninterrupted = torch.load(other / "runs" / arm / "last.pt", weights_only=True)
    for key in ("active", "disc"):
        for name in resumed[key]:
            torch.testing.assert_close(
                resumed[key][name], uninterrupted[key][name], atol=0, rtol=0
            )
    assert resumed["state"]["history"] == uninterrupted["state"]["history"]
    assert resumed["state"]["status"] == "complete"
    assert study.train(root, arm, **options) == 0
    # the ordinary inference artifact remains loadable by the maintained predictor
    artifact = torch.load(root / "runs" / arm / "latest.pt", weights_only=True)
    assert set(artifact["model_state"]) == set(
        generator(artifact["model_config"]).state_dict()
    )


def test_reserved_test_rows_are_rejected(tmp_path):
    root = fixture_study(tmp_path)
    cfg = study.read_study(root)
    data = Path(cfg["data"])
    document = json.loads((data / "pairs.json").read_text())
    document["rows"][-1]["split"] = "test"
    write_json(data / "pairs.json", document)
    audit = json.loads(Path(cfg["audit"]).read_text())
    audit["pairs_sha256"] = sha256(data / "pairs.json")
    write_json(cfg["audit"], audit)
    with pytest.raises(ValueError, match="Reserved test"):
        study.datasets(cfg)


@pytest.mark.parametrize("arm", study.ARMS)
def test_adaptive_training_resume_and_shared_milestones(tmp_path, arm, monkeypatch):
    root = fixture_study(tmp_path)
    cfg = study.read_study(root)
    cfg.update(
        updates=None,
        milestone_every=2,
        stopping={
            "minimum_updates": 2,
            "relative_improvement": 0.002,
            "lr_patience": 1,
            "stop_patience": 2,
            "lr_floor": 5e-6,
            "l1_limit": 1.05,
        },
    )
    write_json(root / "study.json", cfg)
    proof = json.loads((root / "teacher.json").read_text())
    proof["study_sha256"] = sha256(root / "study.json")
    write_json(root / "teacher.json", proof)
    monkeypatch.setattr(
        study, "evaluate", lambda *args: {"direct_lpips": 0.1, "direct_l1": 0.01}
    )
    options = {"device": "cpu", "features_factory": Features, "metric_factory": Metric}
    assert study.train(root, arm, stop_after=3, **options) == 75
    assert study.train(root, arm, **options) == 0
    output = root / "runs" / arm
    saved = torch.load(output / "last.pt", weights_only=True)
    assert saved["state"]["status"] == "plateau"
    assert saved["state"]["step"] == 8
    assert saved["optimizer"]["param_groups"][0]["lr"] == 5e-6
    best = torch.load(output / "best.pt", weights_only=True)
    assert best["step"] == 2
    assert ("qat_ranges" in best) == ("qat" in arm)
    assert (output / "milestones/step_000000008.pt").is_file()


def test_equal_update_selection_uses_intersection_not_each_arms_endpoint(tmp_path):
    root = fixture_study(tmp_path)
    for index, arm in enumerate(study.ARMS):
        folder = root / "runs" / arm
        (folder / "milestones").mkdir(parents=True)
        write_json(folder / "progress.json", {"status": "plateau"})
        for step in (2, 4) if index == 0 else (2, 4, 6):
            (folder / "milestones" / f"step_{step:09}.pt").write_bytes(b"fixture")
    result = study.common(root)
    assert result["step"] == 4
    assert set(result["models"]) == set(study.ARMS)
