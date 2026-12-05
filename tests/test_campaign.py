"""Numerical, resume, privacy and scheduler controls for the campaign"""

import json
from pathlib import Path
import subprocess
import zipfile
import numpy as np
from PIL import Image
import pytest

torch = pytest.importorskip("torch")
from tinysr.common.io import sha256
from tinysr.models.generative import generator, initialize
from tinysr.training.campaign import make_plan, read_plan, DEFAULTS, submit
from tinysr.training.campaign_data import audit, CampaignPairs, training_loader
from tinysr.training.campaign_engine import run
from tinysr.training.campaign_losses import VGGFeatures
from tinysr.evaluation.campaign_review import selected_review


@pytest.fixture(autouse=True)
def threads():
    torch.set_num_threads(1)


def dataset(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    rows = []
    for i, split in enumerate(["train"] * 4 + ["val"]):
        path = root / f"{i}.png"
        a = np.random.default_rng(i).integers(0, 256, (1024, 1024, 3), np.uint8)
        Image.fromarray(a).save(path)
        rows.append(
            {"id": i, "split": split, "path": path.name, "sha256": sha256(path)}
        )
    (root / "pairs.json").write_text(json.dumps({"rows": rows}))
    membership = tmp_path / "members.json"
    membership.write_text(json.dumps({"pairs": rows}))
    receipt = tmp_path / "audit.json"
    audit(root, receipt, membership)
    return root, receipt, rows


class TestFeatures(torch.nn.Module):
    __test__ = False

    def __init__(self, path):
        super().__init__()

    def distance(self, a, b):
        return (a - b).abs().mean()

    def forward(self, a, b):
        return self.distance(a, b)


def config(objective="gan", stage="objective"):
    return {
        **DEFAULTS,
        "input_size": 8,
        "micro_batch": 1,
        "batch_size": 2,
        "workers": 0,
        "stage": stage,
        "objective": objective,
        "schedule_epochs": 2,
        "minimum_warm_epochs": 1,
        "checkpoint_every": 1,
        "patch_size": 16,
        "discriminator_width": 4,
        "model": {
            "architecture": "residual",
            "channels": 4,
            "blocks": 1,
            "scale": 3,
            "input_size": 128,
        },
        "loss_weights": {
            "pixel": 1.0,
            "perceptual": 0.1 if objective != "pixel" else 0,
            "adversarial": 0.005 if objective == "gan" else 0,
        },
    }


def test_plan_has_fourteen_candidates_with_shared_bases(tmp_path):
    path = tmp_path / "plan.json"
    make_plan(path)
    plan = read_plan(path)
    final = [n for n in plan["nodes"] if n["config"]["stage"] == "objective"]
    assert len(final) == 14 and len(plan["nodes"]) == 19
    assert sum(n["config"]["objective"] == "gan" for n in final) == 6
    assert all(
        n["config"]["total_updates"] == 400000
        and n["config"]["schedule_epochs"] is None
        for n in final
    )
    assert all(
        n["config"]["schedule_epochs"] is None
        for n in plan["nodes"]
        if n["config"]["stage"] == "warm"
    )
    for scale in (3, 8):
        small = [n for n in final if n["id"].startswith(f"small_{scale}")]
        assert len({n["parent"] for n in small}) == 1
    with pytest.raises(FileExistsError):
        make_plan(path)


@pytest.mark.parametrize(
    "kind,scale", [("residual", 3), ("residual", 8), ("dense", 3), ("dense", 8)]
)
def test_generator_shapes_and_zero_head(kind, scale):
    model = generator(
        {"architecture": kind, "channels": 4, "blocks": 1, "scale": scale}
    )
    low = torch.rand(1, 3, 8, 8)
    base = torch.rand(1, 3, 8 * scale, 8 * scale)
    assert torch.equal(model(low, base), base)
    (model(low, base) - 0.2).square().mean().backward()
    assert model.output.weight.grad.abs().sum() > 0


def test_transfer_body_and_complete_weights(tmp_path):
    cfg = {"architecture": "residual", "channels": 4, "blocks": 1, "scale": 8}
    model = generator(cfg)
    checkpoint = tmp_path / "source.pt"
    torch.save({"model_config": cfg, "model_state": model.state_dict()}, checkpoint)
    other = generator(cfg)
    assert initialize(other, cfg, checkpoint) == "full_generator"
    assert all(
        torch.equal(v, other.state_dict()[k]) for k, v in model.state_dict().items()
    )
    cfg3 = {**cfg, "scale": 3}
    small = generator(cfg3)
    assert initialize(small, cfg3, checkpoint) == "feature_body_only"
    assert torch.equal(small.input.weight, model.input.weight)
    with pytest.raises(ValueError):
        initialize(
            generator({**cfg, "channels": 8}), {**cfg, "channels": 8}, checkpoint
        )
    # dense objective branches must load their complete prepared dense parent
    dense_cfg = {**cfg, "architecture": "dense"}
    dense = generator(dense_cfg)
    torch.save(
        {"model_config": dense_cfg, "model_state": dense.state_dict()}, checkpoint
    )
    target = generator(dense_cfg)
    assert initialize(target, dense_cfg, checkpoint) == "full_generator"
    assert all(
        torch.equal(v, target.state_dict()[k]) for k, v in dense.state_dict().items()
    )


def test_milestone_learning_rate_and_ema():
    from tinysr.training.campaign_engine import objective_lr, update_ema

    assert objective_lr(DEFAULTS, 0) == 1e-4
    assert objective_lr(DEFAULTS, 49999) == 1e-4
    assert objective_lr(DEFAULTS, 50000) == 5e-5
    assert objective_lr(DEFAULTS, 300000) == 6.25e-6
    current = torch.nn.Linear(2, 1)
    average = torch.nn.Linear(2, 1)
    with torch.no_grad():
        current.weight.fill_(2)
        average.weight.zero_()
    update_ema(average, current, 0.5)
    assert torch.equal(average.weight, torch.ones_like(average.weight))


def test_lpips_calibration_and_identical_inputs(tmp_path):
    from tinysr.training.campaign_metrics import AlexLPIPS

    # fixture assets test calibration and shape handling without a network download
    torch.save(
        {
            "features." + k: v
            for k, v in torch.nn.Sequential(
                torch.nn.Conv2d(3, 64, 11, stride=4, padding=2),
                torch.nn.ReLU(),
                torch.nn.MaxPool2d(3, 2),
                torch.nn.Conv2d(64, 192, 5, padding=2),
                torch.nn.ReLU(),
                torch.nn.MaxPool2d(3, 2),
                torch.nn.Conv2d(192, 384, 3, padding=1),
                torch.nn.ReLU(),
                torch.nn.Conv2d(384, 256, 3, padding=1),
                torch.nn.ReLU(),
                torch.nn.Conv2d(256, 256, 3, padding=1),
                torch.nn.ReLU(),
            )
            .state_dict()
            .items()
        },
        tmp_path / "alexnet.pth",
    )
    torch.save(
        {
            f"lin{i}.model.1.weight": torch.ones(1, c, 1, 1)
            for i, c in enumerate((64, 192, 384, 256, 256))
        },
        tmp_path / "lpips_alex.pth",
    )
    metric = AlexLPIPS(tmp_path, verify=False)
    image = torch.rand(1, 3, 64, 64)
    assert float(metric(image, image)) == 0
    assert float(metric(image, 1 - image)) > 0
    assert all(not p.requires_grad for p in metric.parameters())
    with pytest.raises(ValueError):
        AlexLPIPS(tmp_path)


def test_dataset_pair_geometry_and_repeatable_prefetch(tmp_path):
    root, receipt, rows = dataset(tmp_path)
    pairs = CampaignPairs(root, rows[:4], 8, 8, 123, True)
    for mode in ("direct", "two_step"):
        low, base, high = pairs[0, 0, mode]
        assert low.shape == (3, 8, 8) and high.shape == base.shape == (3, 64, 64)
        assert torch.equal(low, pairs[0, 0, mode][0])
    first = list(training_loader(pairs, 2, 0, 2, 1, 0))
    resumed = list(training_loader(pairs, 2, 1, 2, 1, 0))
    assert all(
        torch.equal(a, b) for ra, rb in zip(first[2:], resumed) for a, b in zip(ra, rb)
    )


@pytest.mark.parametrize("objective", ["pixel", "perceptual", "gan"])
def test_exact_cpu_resume_includes_both_optimizers(tmp_path, objective):
    root, receipt, _ = dataset(tmp_path)
    vgg = tmp_path / "asset"
    vgg.write_bytes(b"fixture")
    cfg = config(objective)
    assert (
        run(
            cfg,
            root,
            receipt,
            tmp_path / "whole",
            vgg,
            device="cpu",
            features_factory=TestFeatures,
            metrics_factory=TestFeatures,
        )
        == 0
    )
    assert (
        run(
            cfg,
            root,
            receipt,
            tmp_path / "split",
            vgg,
            device="cpu",
            stop_after_updates=1,
            features_factory=TestFeatures,
            metrics_factory=TestFeatures,
        )
        == 75
    )
    assert (
        run(
            cfg,
            root,
            receipt,
            tmp_path / "split",
            vgg,
            device="cpu",
            features_factory=TestFeatures,
            metrics_factory=TestFeatures,
        )
        == 0
    )
    whole = torch.load(tmp_path / "whole/last.pt", weights_only=True)
    split = torch.load(tmp_path / "split/last.pt", weights_only=True)
    for label in ("model", "ema", "discriminator"):
        if whole[label] is not None:
            assert all(torch.equal(v, split[label][k]) for k, v in whole[label].items())
    assert whole["state"]["history"] == split["state"]["history"]
    assert whole["state"]["step"] == 4
    with zipfile.ZipFile(tmp_path / "split/metrics_only.zip") as archive:
        text = archive.read("metrics.json").decode()
        assert str(tmp_path) not in text and "sha256" not in text
        assert json.loads(text)["objective"] == objective
    with pytest.raises(ValueError, match="identity"):
        run(
            {**cfg, "learning_rate": 0.1},
            root,
            receipt,
            tmp_path / "split",
            vgg,
            device="cpu",
            features_factory=TestFeatures,
            metrics_factory=TestFeatures,
        )


def test_warm_ready_and_extension(tmp_path):
    root, receipt, _ = dataset(tmp_path)
    vgg = tmp_path / "asset"
    vgg.write_bytes(b"test")
    cfg = config("pixel", "warm")
    run(
        cfg,
        root,
        receipt,
        tmp_path / "warm",
        vgg,
        device="cpu",
        features_factory=TestFeatures,
        metrics_factory=TestFeatures,
    )
    assert (tmp_path / "warm/ready.pt").exists()
    (tmp_path / "warm/ready.pt").unlink()
    run(
        cfg,
        root,
        receipt,
        tmp_path / "warm",
        vgg,
        device="cpu",
        features_factory=TestFeatures,
        metrics_factory=TestFeatures,
    )
    assert (tmp_path / "warm/ready.pt").exists()
    cfg = config("gan")
    run(
        cfg,
        root,
        receipt,
        tmp_path / "gan",
        vgg,
        device="cpu",
        features_factory=TestFeatures,
        metrics_factory=TestFeatures,
    )
    run(
        cfg,
        root,
        receipt,
        tmp_path / "gan",
        vgg,
        device="cpu",
        until_epoch=3,
        features_factory=TestFeatures,
        metrics_factory=TestFeatures,
    )
    assert torch.load(tmp_path / "gan/last.pt", weights_only=True)["state"]["step"] == 6


def test_update_schedule_and_adaptive_preparation_without_epoch_cap(tmp_path):
    root, receipt, _ = dataset(tmp_path)
    vgg = tmp_path / "asset"
    vgg.write_bytes(b"test")
    cfg = {**config("gan"), "schedule_epochs": None, "total_updates": 4}
    run(
        cfg,
        root,
        receipt,
        tmp_path / "objective",
        vgg,
        device="cpu",
        features_factory=TestFeatures,
        metrics_factory=TestFeatures,
    )
    state = torch.load(tmp_path / "objective/last.pt", weights_only=True)["state"]
    assert state["step"] == 4 and state["status"] == "schedule_complete"
    # a deliberately impossible improvement threshold exercises patience at the LR floor
    cfg = {
        **config("pixel", "warm"),
        "schedule_epochs": None,
        "plateau_patience": 1,
        "minimum_warm_epochs": 1,
        "relative_improvement": 1.0,
        "minimum_learning_rate": DEFAULTS["learning_rate"],
    }
    run(
        cfg,
        root,
        receipt,
        tmp_path / "preparation",
        vgg,
        device="cpu",
        features_factory=TestFeatures,
        metrics_factory=TestFeatures,
    )
    state = torch.load(tmp_path / "preparation/last.pt", weights_only=True)["state"]
    assert state["epoch"] == 1 and state["status"] == "warm_plateau"
    assert (tmp_path / "preparation/ready.pt").exists()


def test_audit_rejects_test_members_and_changed_files(tmp_path):
    from tinysr.training.campaign_data import checked_rows

    root, receipt, rows = dataset(tmp_path)
    (root / rows[0]["path"]).touch()
    with pytest.raises(ValueError, match="changed"):
        checked_rows(root, receipt)
    doc = json.loads((root / "pairs.json").read_text())
    doc["rows"][0]["split"] = "test"
    (root / "pairs.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        audit(root, tmp_path / "new", tmp_path / "members.json")


def test_full_output_review_preserves_sizes(tmp_path):
    from tinysr.camera.alignment import crop_from_rectangle

    for scale in (3, 8):
        cfg = {
            "architecture": "residual",
            "channels": 4,
            "blocks": 1,
            "scale": scale,
            "input_size": 128,
        }
        checkpoint = tmp_path / f"model{scale}.pt"
        torch.save(
            {"model_config": cfg, "model_state": generator(cfg).state_dict()},
            checkpoint,
        )
        source = Image.new("RGB", (128, 128), (80, 90, 100))
        sheet, output = selected_review(
            source,
            crop_from_rectangle((0, 0, 128, 128)),
            checkpoint,
            tmp_path / f"review{scale}",
            "cpu",
        )
        folder = output / "local_only/sample_001"
        if scale == 8:
            assert Image.open(folder / "native_8x_model.png").size == (1024, 1024)
            assert Image.open(folder / "reduced_2_then_8x_model.png").size == (512, 512)
        else:
            assert Image.open(folder / "recover_3x_model.png").size == (126, 126)
        with zipfile.ZipFile(output / "metrics_only.zip") as archive:
            rows = json.loads(archive.read("metrics.json"))["samples"]
            assert all(r["has_hr_reference"] == (scale == 3) for r in rows)


def test_full_output_crop_does_not_force_legacy_eight_pixel_alignment():
    from tinysr.camera.alignment import crop_from_rectangle
    from tinysr.evaluation.reconstruction import reference_crop

    image = Image.new("RGB", (130, 130))
    crop = crop_from_rectangle((0, 0, 130, 130))
    assert reference_crop(image, crop)[0].size == (128, 128)
    assert reference_crop(image, crop, multiple=1)[0].size == (130, 130)


def test_vgg_fixed_features_and_input_gradients(tmp_path):
    # generated weights verify feature plumbing, not pretrained perceptual quality
    layers = []
    previous = 3
    for channels in (
        64,
        64,
        "pool",
        128,
        128,
        "pool",
        256,
        256,
        256,
        256,
        "pool",
        512,
        512,
        512,
        512,
        "pool",
        512,
        512,
        512,
        512,
    ):
        if channels == "pool":
            layers.append(torch.nn.MaxPool2d(2))
        else:
            layers.extend(
                (
                    torch.nn.Conv2d(previous, channels, 3, padding=1),
                    torch.nn.ReLU(inplace=False),
                )
            )
            previous = channels
    weights = torch.nn.Sequential(*layers[:35]).state_dict()
    path = tmp_path / "vgg.pth"
    torch.save({"features." + k: v for k, v in weights.items()}, path)
    features = VGGFeatures(path, verify=False)
    a = torch.rand(1, 3, 16, 16, requires_grad=True)
    b = torch.rand_like(a)
    features.distance(a, b).backward()
    assert a.grad.abs().sum() > 0
    assert all(not p.requires_grad and p.grad is None for p in features.parameters())
    with pytest.raises(ValueError):
        VGGFeatures(path)


def test_slurm_long_limit_and_dependencies(tmp_path, monkeypatch):
    path = tmp_path / "plan"
    make_plan(path)
    for name in ("data", "audit", "vgg", "original"):
        (tmp_path / name).write_bytes(b"fixture")
    from tinysr.training.campaign_metrics import ASSETS

    for name in ASSETS:
        (tmp_path / name).write_bytes(b"fixture")
    (tmp_path / "preflight").mkdir()
    (tmp_path / "preflight/preflight.json").write_text(
        json.dumps(
            {
                "schema": "tinysr.campaign_preflight.v1",
                "device": "cuda",
                "plan_sha256": sha256(path),
                "vgg_sha256": sha256(tmp_path / "vgg"),
                "metric_assets": {name: sha256(tmp_path / name) for name in ASSETS},
            }
        )
    )
    commands = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: None)

    def launch(command, **kwargs):
        commands.append(command)
        return str(100 + len(commands)) + "\n"

    monkeypatch.setattr(subprocess, "check_output", launch)
    jobs = submit(
        path,
        tmp_path / "runs",
        *(tmp_path / n for n in ("data", "audit", "vgg", "original")),
    )
    assert len(jobs) == 19
    assert all(
        "--time=5-00:00:00" in c and "--signal=B:USR1@180" in c for c in commands
    )
    small = [
        c for c in commands if any(x.startswith("--job-name=sr-small_3_") for x in c)
    ]
    assert all("--dependency=afterok:" + jobs["warm_small_3"] in c for c in small)
    submit(
        path,
        tmp_path / "runs",
        *(tmp_path / n for n in ("data", "audit", "vgg", "original")),
    )
    assert len(commands) == 19


def test_validation_pause_resumes_without_repeating_training(tmp_path, monkeypatch):
    from tinysr.training import campaign_engine as engine

    root, receipt, _ = dataset(tmp_path)
    vgg = tmp_path / "asset"
    vgg.write_bytes(b"fixture")
    cfg = config("gan")
    run(
        cfg,
        root,
        receipt,
        tmp_path / "whole",
        vgg,
        device="cpu",
        features_factory=TestFeatures,
        metrics_factory=TestFeatures,
    )
    original = engine.evaluate
    calls = []

    def interrupt(*args):
        calls.append(1)
        if len(calls) == 2:
            args[-1].set()
            return None
        return original(*args)

    monkeypatch.setattr(engine, "evaluate", interrupt)
    assert (
        run(
            cfg,
            root,
            receipt,
            tmp_path / "split",
            vgg,
            device="cpu",
            features_factory=TestFeatures,
            metrics_factory=TestFeatures,
        )
        == 75
    )
    saved = torch.load(tmp_path / "split/last.pt", weights_only=True)
    assert saved["state"]["step"] == 2 and saved["state"]["epoch"] == 0
    monkeypatch.setattr(engine, "evaluate", original)
    run(
        cfg,
        root,
        receipt,
        tmp_path / "split",
        vgg,
        device="cpu",
        features_factory=TestFeatures,
        metrics_factory=TestFeatures,
    )
    a = torch.load(tmp_path / "whole/last.pt", weights_only=True)
    b = torch.load(tmp_path / "split/last.pt", weights_only=True)
    assert a["state"]["history"] == b["state"]["history"]
    assert all(torch.equal(v, b["model"][k]) for k, v in a["model"].items())


def test_worker_forwards_warning_and_requeues_same_job(tmp_path):
    import os, signal, time

    if not hasattr(signal, "SIGUSR1"):
        pytest.skip("POSIX signal contract")
    python = tmp_path / "python"
    python.write_text(
        '#!/usr/bin/env python3\nimport signal,sys,time,os\nfrom pathlib import Path\nsignal.signal(signal.SIGUSR1,lambda *a:sys.exit(75))\nPath("ready").write_text(str(os.getpid()))\nwhile True:time.sleep(.01)\n'
    )
    python.chmod(0o755)
    control = tmp_path / "scontrol"
    control.write_text('#!/bin/bash\nprintf "%s\\n" "$*" > requeued\n')
    control.chmod(0o755)
    script = Path("scripts/campaign.slurm").resolve()
    process = subprocess.Popen(
        [
            "bash",
            str(script),
            "plan",
            "node",
            "root",
            "data",
            "audit",
            "vgg",
            "original",
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "TINYSR_PYTHON": str(python),
            "SLURM_JOB_ID": "12345",
            "PATH": str(tmp_path) + ":" + os.environ["PATH"],
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 5
        while not (tmp_path / "ready").exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert (tmp_path / "ready").exists()
        process.send_signal(signal.SIGUSR1)
        stdout, stderr = process.communicate(timeout=5)
        assert process.returncode == 0, (stdout, stderr)
        assert (tmp_path / "requeued").read_text().strip() == "requeue 12345"
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        if (tmp_path / "ready").exists():
            try:
                os.kill(int((tmp_path / "ready").read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_manual_stop_is_saved_without_requesting_requeue(tmp_path, monkeypatch):
    import signal
    from tinysr.training import campaign_engine as engine

    root, receipt, _ = dataset(tmp_path)
    vgg = tmp_path / "asset"
    vgg.write_bytes(b"fixture")

    def interrupt(*args):
        # raise locally so Windows runs the handler instead of terminating pytest
        signal.raise_signal(signal.SIGINT)
        return None

    monkeypatch.setattr(engine, "evaluate", interrupt)
    assert (
        run(
            config(),
            root,
            receipt,
            tmp_path / "paused",
            vgg,
            device="cpu",
            features_factory=TestFeatures,
            metrics_factory=TestFeatures,
        )
        == 130
    )
    assert (tmp_path / "paused/last.pt").exists()


def test_import_keeps_gan_state_and_open_ended_crosses_schedule(tmp_path):
    from tinysr.training import campaign_engine as engine

    root, receipt, _ = dataset(tmp_path)
    asset = tmp_path / "asset"
    asset.write_bytes(b"fixture")
    cfg = config()
    options = dict(
        device="cpu", features_factory=TestFeatures, metrics_factory=TestFeatures
    )
    engine.run(cfg, root, receipt, tmp_path / "whole", asset, until_epoch=3, **options)
    engine.run(cfg, root, receipt, tmp_path / "source", asset, **options)
    source = tmp_path / "source/last.pt"
    saved = torch.load(source, weights_only=True)
    # simulate a reviewed trainer update while preserving model and data identities
    saved["identity"]["code"]["campaign_engine.py"] = "earlier trainer"
    saved["identity"]["code"]["face_sr.py"] = (
        "dfe1b67219a0e58380b7f0152639df17abe80843cd793d8cf60493bdbe3f2c75"
    )
    saved["identity"]["code"]["generative.py"] = (
        "6ebd2a081b338dbbb7186b9605424fe7746dd846a6220063cf88c98af47c29b2"
    )
    torch.save(saved, source)
    original_hash = sha256(source)
    assert (
        engine.run(
            cfg,
            root,
            receipt,
            tmp_path / "imported",
            asset,
            open_ended=True,
            resume_from=source,
            stop_after_updates=6,
            **options,
        )
        == 75
    )
    a = torch.load(tmp_path / "whole/last.pt", weights_only=True)
    b = torch.load(tmp_path / "imported/last.pt", weights_only=True)
    assert b["state"]["step"] == 6 > cfg["schedule_epochs"] * 2
    for key in ("model", "ema", "discriminator"):
        assert all(torch.equal(v, b[key][k]) for k, v in a[key].items())
    for key in ("optimizer", "d_optimizer"):
        for index, values in a[key]["state"].items():
            assert all(
                torch.equal(v, b[key]["state"][index][name])
                for name, v in values.items()
            )
    assert sha256(source) == original_hash
    assert (tmp_path / "imported/best_l1.pt").is_file()
    assert (tmp_path / "imported/import.json").is_file()
    assert (
        json.loads((tmp_path / "imported/progress.json").read_text())["status"]
        == "paused"
    )
    with pytest.raises(ValueError, match="incompatible"):
        engine.run(
            {**cfg, "learning_rate": 0.01},
            root,
            receipt,
            tmp_path / "invalid",
            asset,
            open_ended=True,
            resume_from=source,
            **options,
        )
    assert not (tmp_path / "invalid").exists()
    saved["identity"]["code"]["generative.py"] = "unknown architecture source"
    torch.save(saved, source)
    with pytest.raises(ValueError, match="incompatible"):
        engine.run(
            cfg,
            root,
            receipt,
            tmp_path / "unknown",
            asset,
            open_ended=True,
            resume_from=source,
            **options,
        )
    assert not (tmp_path / "unknown").exists()


def test_file_stop_during_validation_exits_without_requeue_and_resumes(
    tmp_path, monkeypatch
):
    from tinysr.training import campaign_engine as engine
    from tinysr.training.campaign_progress import control

    root, receipt, _ = dataset(tmp_path)
    asset = tmp_path / "asset"
    asset.write_bytes(b"fixture")
    output = tmp_path / "runs/node"
    original = engine.evaluate

    def request(*args):
        control(output.parent, output.name, "stop")
        return None

    monkeypatch.setattr(engine, "evaluate", request)
    options = dict(
        device="cpu",
        features_factory=TestFeatures,
        metrics_factory=TestFeatures,
        open_ended=True,
    )
    assert engine.run(config(), root, receipt, output, asset, **options) == 0
    assert (
        json.loads((output / "progress.json").read_text())["status"]
        == "stopped_by_request"
    )
    assert (
        torch.load(output / "last.pt", weights_only=True)["state"]["status"]
        == "stopped_by_request"
    )
    control(output.parent, output.name, "resume")
    monkeypatch.setattr(engine, "evaluate", original)
    assert (
        engine.run(
            config(), root, receipt, output, asset, stop_after_updates=5, **options
        )
        == 75
    )
    assert torch.load(output / "last.pt", weights_only=True)["state"]["step"] == 5


def test_capture_requires_matched_evidence_and_sanitizes_metrics(tmp_path):
    from tinysr.evaluation.campaign_capture import capture

    plan = tmp_path / "plan.json"
    make_plan(plan)
    name = "small_3_gan"
    folder = tmp_path / "runs" / name
    review = folder / "local_only/review/epoch_040"
    review.mkdir(parents=True)
    (folder / "snapshots").mkdir()
    (folder / "snapshots/epoch_040.pt").write_bytes(b"checkpoint fixture")
    row = {"step": 400000, "epoch": 40, "direct_l1": 0.1, "direct_lpips": 0.2}
    metrics = {
        "history": [{"step": 0, "epoch": 0, "direct_l1": 0.3}, row],
        "private_path": str(tmp_path),
        "steps_per_epoch": 10000,
    }
    with zipfile.ZipFile(folder / "metrics_only.zip", "w") as archive:
        archive.writestr("metrics.json", json.dumps(metrics))
    with pytest.raises(FileNotFoundError):
        capture(plan, tmp_path / "runs", tmp_path / "missing", [name])
    assert not (tmp_path / "missing").exists()
    for i in range(1, 4):
        Image.new("RGB", (72, 48), (70, 80, 90)).save(review / f"direct_{i:03}.png")
    capture(plan, tmp_path / "runs", tmp_path / "evidence", [name])
    with zipfile.ZipFile(tmp_path / "evidence/metrics_only.zip") as archive:
        text = archive.read(name + ".json").decode()
        assert str(tmp_path) not in text and "private_path" not in text
        result = json.loads(text)
        assert result["step"] == 400000 and result["training_seconds"] is None
    with zipfile.ZipFile(tmp_path / "evidence/review.zip") as archive:
        assert "local_only/comparison/x3_direct_001.png" in archive.namelist()
    assert json.loads((tmp_path / "evidence/checkpoint_receipt.json").read_text())[0][
        "sha256"
    ]


def test_validation_trends_report_regression_and_stagnation():
    from tinysr.training.campaign_progress import trends

    history = [{"direct_l1": 0.1, "direct_lpips": 0.2, "direct_psnr": 30.0}]
    history += [{"direct_l1": 0.11, "direct_lpips": 0.15, "direct_psnr": 29.0}] * 5
    result = trends(history)
    assert result["direct_l1"]["little_recent_gain"]
    assert result["direct_psnr"]["little_recent_gain"]
    assert not result["direct_lpips"]["little_recent_gain"]
    assert trends(history[:3]) == {}


def test_selected_dense_submission_reuses_parent_without_dependency(tmp_path, capsys):
    path = tmp_path / "plan.json"
    make_plan(path)
    for name in ("data", "audit", "vgg", "original"):
        (tmp_path / name).write_bytes(b"fixture")
    source = tmp_path / "original_runs"
    for scale in (3, 8):
        parent = source / f"warm_dense_{scale}"
        parent.mkdir(parents=True)
        (parent / "ready.pt").write_bytes(b"fixture")
    jobs = submit(
        path,
        tmp_path / "new/runs",
        *(tmp_path / n for n in ("data", "audit", "vgg", "original")),
        dry_run=True,
        nodes=["dense_3_gan", "dense_8_gan"],
        open_ended=True,
        source_root=source,
    )
    text = capsys.readouterr().out
    assert set(jobs) == {"dense_3_gan", "dense_8_gan"}
    assert "--open-ended" in text and "--source-root" in text
    assert "--dependency" not in text


def test_continuation_launcher_quotes_paths_and_records_dependency(tmp_path):
    import os

    if os.name != "posix":
        pytest.skip("POSIX Slurm launcher")

    source = tmp_path / "original campaign"
    source.mkdir()
    (source / "plan.json").write_text("{}")
    destination = tmp_path / "new campaign"
    fake_python = tmp_path / "python"
    fake_python.write_text("#!/bin/bash\nexit 0\n")
    fake_python.chmod(0o755)
    fake_sbatch = tmp_path / "sbatch"
    fake_sbatch.write_text(
        "#!/usr/bin/env python3\nimport json,sys\nfrom pathlib import Path\n"
        'p=Path("calls.json")\na=json.loads(p.read_text()) if p.exists() else []\n'
        "a.append(sys.argv[1:])\np.write_text(json.dumps(a))\nprint(100+len(a))\n"
    )
    fake_sbatch.chmod(0o755)
    env = {
        **os.environ,
        "TINYSR_PYTHON": str(fake_python),
        "TINYSR_SOURCE_CAMPAIGN": str(source),
        "TINYSR_CAMPAIGN": str(destination),
        "TINYSR_DATA": str(tmp_path / "data"),
        "PATH": str(tmp_path) + ":" + os.environ["PATH"],
    }
    script = Path("scripts/campaign_continue.sh").resolve()
    for _ in range(2):
        subprocess.run(
            ["bash", str(script), "dense_3_gan", "dense_8_gan"],
            cwd=tmp_path,
            env=env,
            check=True,
            capture_output=True,
        )
    calls = json.loads((tmp_path / "calls.json").read_text())
    assert len(calls) == 2
    assert "--dependency=afterok:101" in calls[1]
    assert "--gpus=1" in calls[0]
    assert "--partition=cpu" in calls[1]
    assert (destination / "launch.txt").read_text() == "preflight=101\nsubmit=102\n"
