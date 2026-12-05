"""Check identity loss gradients, matched initialization and exact CPU resume"""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import zipfile

import pytest

torch = pytest.importorskip("torch")
from torch.nn import functional as F

from tinysr.common.io import sha256
from tinysr.models.generative import generator
from tinysr.training.campaign_engine import run
from tinysr.training.campaign_identity import (
    METHODS,
    IdentityFeedback,
    ShuffledPairs,
    identity_penalty,
    shuffled_indices,
    prune_reviews,
)
from tinysr.training.campaign_identity_plan import prepare
from tinysr.training.campaign_progress import trends
from test_campaign import dataset, config, TestFeatures


class FakeEmbedding(torch.nn.Module):
    """Supply a small differentiable embedding without downloading face weights"""

    def __init__(self, folder, name):
        super().__init__()
        values = torch.linspace(0.5, 1.5, 48)
        self.weight = torch.nn.Parameter(values.roll(int(name == "casia-webface")))

    def forward(self, rgb):
        values = F.adaptive_avg_pool2d(rgb.clamp(0, 1), (4, 4)).flatten(1)
        return F.normalize(values * self.weight, dim=1)


class FakeFeedback(IdentityFeedback):
    def __init__(self, cfg, device):
        super().__init__(cfg, device, embedding_factory=FakeEmbedding)


@pytest.fixture(params=(3, 8))
def source(tmp_path, request):
    root, audit, rows = dataset(tmp_path)
    vgg = tmp_path / "vgg"
    vgg.write_bytes(b"fixture")
    cfg = config("gan")
    cfg["model"]["scale"] = request.param
    cfg.update(total_updates=4, lr_milestones=[])
    output = tmp_path / "original"
    run(
        cfg,
        root,
        audit,
        output,
        vgg,
        device="cpu",
        features_factory=TestFeatures,
        metrics_factory=TestFeatures,
    )
    pixel = tmp_path / "pixel.pt"
    # give the frozen pixel control an explicitly labeled inference checkpoint
    torch.save(
        {
            "model_config": cfg["model"],
            "model_state": generator(cfg["model"]).state_dict(),
            "objective": "pixel",
        },
        pixel,
    )
    return root, audit, rows, vgg, cfg, output, pixel


def identity_config(source, method):
    root, audit, rows, vgg, cfg, original, pixel = source
    result = deepcopy(cfg)
    checkpoint = original / "last.pt"
    result["identity_training"] = {
        "method": method,
        "weight": 0 if method == "none" else 0.05,
        "assets": str(pixel.parent),
        "pixel": str(pixel),
        "checkpoint": str(checkpoint),
        "downscaled_size": 4,
        "files": {str(pixel): sha256(pixel), str(checkpoint): sha256(checkpoint)},
    }
    result.update(adversarial_ramp_epochs=0, lr_milestones=[], schedule_epochs=None)
    return result


def test_bounded_penalty_only_backpropagates_below_the_detached_threshold():
    similarity = torch.tensor([0.4, 0.8], requires_grad=True)
    threshold = torch.tensor([0.6, 0.6], requires_grad=True)
    loss = identity_penalty("bounded", similarity, threshold)
    loss.backward()
    assert float(loss.detach()) == pytest.approx(0.1)
    assert similarity.grad.tolist() == [-0.5, 0]
    assert threshold.grad is None


def test_shuffle_has_no_self_assignment_and_preserves_all_donors():
    mapping = shuffled_indices(20, 1337)
    assert sorted(mapping) == list(range(20))
    assert all(i != donor for i, donor in enumerate(mapping))
    assert mapping == shuffled_indices(20, 1337)


def test_shuffle_keeps_the_original_inputs_and_the_donors_own_augmentation(source):
    from tinysr.training.campaign_data import CampaignPairs

    root, _, rows, *_ = source
    rows = [r for r in rows if r["split"] == "train"]
    original = CampaignPairs(root, rows, 8, 8, 1337, True)
    shuffled = ShuffledPairs(root, rows, 8, 8, 1337, True)
    for epoch in (0, 1):
        for i in range(len(rows)):
            values = shuffled[i, epoch, "train"]
            assert all(
                torch.equal(a, b)
                for a, b in zip(values[:3], original[i, epoch, "train"])
            )
            assert all(
                torch.equal(a, b)
                for a, b in zip(
                    values[3:], original[shuffled.donors[i], epoch, "train"]
                )
            )


@pytest.mark.parametrize("method", METHODS)
def test_identity_feedback_freezes_references_but_reaches_generated_pixels(
    source, method
):
    feedback = FakeFeedback(identity_config(source, method)["identity_training"], "cpu")
    low = torch.rand(1, 3, 8, 8)
    side = 8 * source[4]["model"]["scale"]
    high = torch.rand(1, 3, side, side)
    base = F.interpolate(low, (side, side), mode="bicubic", align_corners=False)
    prediction = (torch.rand_like(high) * 0.8 + 0.1).requires_grad_()
    loss = feedback.loss(
        prediction, low, base, high, (low.flip(-1), base.flip(-1), high.flip(-1))
    )
    loss.backward()
    assert torch.isfinite(prediction.grad).all()
    if method == "conventional":
        assert prediction.grad.norm() > 0
    for net in (feedback.training, feedback.evaluation, feedback.pixel):
        assert all(not p.requires_grad and p.grad is None for p in net.parameters())
    scores = feedback.measure(prediction, low, base, high, "case")
    assert all(torch.isfinite(torch.tensor(v)) for v in scores.values())


@pytest.mark.parametrize("method", METHODS)
def test_identity_fork_matches_initial_scores_and_resumes_exactly(
    source, tmp_path, method
):
    root, audit, _, vgg, _, original, _ = source
    cfg = identity_config(source, method)
    options = dict(
        device="cpu",
        features_factory=TestFeatures,
        metrics_factory=TestFeatures,
        feedback_factory=FakeFeedback,
    )
    whole, split = tmp_path / "whole", tmp_path / "split"
    assert run(cfg, root, audit, whole, vgg, until_epoch=2, **options) == 0
    assert (
        run(
            cfg, root, audit, split, vgg, until_epoch=2, stop_after_updates=1, **options
        )
        == 75
    )
    assert run(cfg, root, audit, split, vgg, until_epoch=2, **options) == 0
    a = torch.load(whole / "last.pt", weights_only=True)
    b = torch.load(split / "last.pt", weights_only=True)
    old = torch.load(original / "last.pt", weights_only=True)
    assert a["state"]["initialization_step"] == 4
    assert a["state"]["step"] == 4
    assert a["state"]["history"] == b["state"]["history"]
    assert (
        a["state"]["history"][0]["direct_lpips"]
        == old["state"]["history"][-1]["direct_lpips"]
    )
    for field in ("model", "ema", "discriminator"):
        assert all(
            torch.equal(value, b[field][name]) for name, value in a[field].items()
        )
    for field in ("optimizer", "d_optimizer"):
        for key, values in a[field]["state"].items():
            for name, value in values.items():
                assert torch.equal(value, b[field]["state"][key][name])
    with zipfile.ZipFile(whole / "metrics_only.zip") as archive:
        record = archive.read("metrics.json").decode()
        assert str(tmp_path) not in record
        assert json.loads(record)["identity_training"]["method"] == method


def test_identity_asset_changes_are_rejected(source):
    cfg = identity_config(source, "bounded")["identity_training"]
    Path(cfg["pixel"]).write_bytes(b"changed asset")
    with pytest.raises(ValueError, match="asset changed"):
        FakeFeedback(cfg, "cpu")


def test_preflight_exercises_every_identity_method(source, monkeypatch):
    from tinysr.training import campaign_identity

    monkeypatch.setattr(campaign_identity, "IdentityFeedback", FakeFeedback)
    nodes = [
        {"id": method, "config": identity_config(source, method)} for method in METHODS
    ]
    results = campaign_identity.preflight_identity(
        {"nodes": nodes}, TestFeatures(source[3]), "cpu"
    )
    assert [r["id"] for r in results] == list(METHODS)
    assert all(r["peak_allocated_bytes"] is None for r in results)


def test_plan_has_six_matched_open_ended_configurations(source, tmp_path):
    _, _, _, _, cfg, original, pixel = source
    campaign = tmp_path / "campaign"
    scale = cfg["model"]["scale"]
    target = campaign / f"runs/large_{scale}_gan"
    target.mkdir(parents=True)
    import shutil

    shutil.copyfile(original / "last.pt", target / "last.pt")
    (campaign / f"runs/large_{scale}_pixel").mkdir()
    shutil.copyfile(pixel, campaign / f"runs/large_{scale}_pixel/best_l1.pt")
    (campaign / "plan.json").write_text(
        json.dumps(
            {
                "schema": "tinysr.campaign_plan.v1",
                "nodes": [{"id": f"large_{scale}_gan", "parent": None, "config": cfg}],
            }
        )
    )
    assets = tmp_path / "assets"
    assets.mkdir()
    from tinysr.training.campaign_identity import FACE_WEIGHTS

    for name in FACE_WEIGHTS.values():
        (assets / name).write_bytes(b"fixture recognizer")
    output = tmp_path / "identity"
    prepare(campaign, output, assets, [scale])
    plan = json.loads((output / "plan.json").read_text())
    assert len(plan["nodes"]) == 6
    configs = [n["config"] for n in plan["nodes"]]
    assert {c["identity_training"]["method"] for c in configs} == set(METHODS)
    assert len({c["identity_training"]["checkpoint"] for c in configs}) == 1
    assert all(
        c["lr_milestones"] == [] and c["schedule_epochs"] is None for c in configs
    )
    assert all(c["seed"] == 1337 for c in configs)
    assert (campaign / f"runs/large_{scale}_gan/last.pt").read_bytes() == (
        output / f"initial/large_{scale}_gan.pt"
    ).read_bytes()


def test_identity_trends_use_the_correct_direction():
    history = [
        {
            "direct_identity_cosine": 0.5 + i * 0.01,
            "direct_identity_shortfall": 0.2 - i * 0.01,
        }
        for i in range(8)
    ]
    result = trends(history)
    assert result["direct_identity_cosine"]["relative_gain"] > 0
    assert result["direct_identity_shortfall"]["relative_gain"] > 0


def test_review_retention_preserves_initial_recent_and_best(tmp_path):
    history = []
    for epoch in range(10):
        folder = tmp_path / "local_only/review" / f"epoch_{epoch:03}"
        folder.mkdir(parents=True)
        (folder / "direct_001.png").write_bytes(b"fixture")
        snapshots = tmp_path / "snapshots"
        snapshots.mkdir(exist_ok=True)
        (snapshots / f"epoch_{epoch:03}.pt").write_bytes(b"fixture")
        history.append(
            {
                "epoch": epoch,
                "direct_lpips": abs(epoch - 3),
                "direct_identity_cosine": -abs(epoch - 5),
            }
        )
    prune_reviews(tmp_path, history)
    assert {int(p.stem.split("_")[-1]) for p in snapshots.iterdir()} == {
        0,
        1,
        2,
        3,
        4,
        5,
        7,
        8,
        9,
    }


def test_launcher_queues_preparation_preflight_dispatch_and_avoids_duplicates(tmp_path):
    import os

    if os.name == "nt":
        pytest.skip("Bash submission contract runs on Linux")
    work = tmp_path / "source with spaces"
    work.mkdir()
    original = tmp_path / "original with spaces"
    original.mkdir()
    bin_folder = tmp_path / "bin"
    bin_folder.mkdir()
    stub = bin_folder / "sbatch"
    stub.write_text(
        "#!/usr/bin/env python3\nimport json,sys\nfrom pathlib import Path\n"
        'p=Path("calls.jsonl")\nrows=p.read_text().splitlines() if p.exists() else []\n'
        'with p.open("a") as f:f.write(json.dumps(sys.argv[1:])+"\\n")\n'
        'print(str(900+len(rows))+";cluster")\n'
    )
    stub.chmod(0o755)
    env = dict(
        os.environ,
        PATH=str(bin_folder) + os.pathsep + os.environ["PATH"],
        TINYSR_PYTHON="/test/python",
        TINYSR_SOURCE_CAMPAIGN=str(original),
        TINYSR_CAMPAIGN=str(tmp_path / "study with spaces"),
        TINYSR_DATA="/test/data",
        TINYSR_CONSTRAINT="a100",
        TINYSR_ACCOUNT="shared_project",
    )
    script = Path("scripts/campaign_identity_start.sh").resolve()
    subprocess.run(["bash", str(script)], cwd=work, env=env, check=True)
    calls = [json.loads(row) for row in (work / "calls.jsonl").read_text().splitlines()]
    assert len(calls) == 3
    assert "--dependency=afterok:900" in calls[1]
    assert "--dependency=afterok:901" in calls[2]
    assert "--gpus=1" in calls[1] and "--constraint=a100" in calls[1]
    assert all("--account=shared_project" in call for call in calls)
    subprocess.run(["bash", str(script)], cwd=work, env=env, check=True)
    assert len((work / "calls.jsonl").read_text().splitlines()) == 3
