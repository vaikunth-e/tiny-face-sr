"""Matched fine-tuning, teacher screening and complete-update resumption"""

import argparse
import json
import shutil
import signal
import time
import zipfile
from pathlib import Path
from threading import Event

import torch
from torch.nn import functional as F

from tinysr.common.device import select_device
from tinysr.common.io import sha256, write_json
from tinysr.models.generative import PatchDiscriminator, generator
from tinysr.models.quality_quantization import QuantizedStudent
from tinysr.training.campaign_data import CampaignPairs, checked_rows, training_loader
from tinysr.training.campaign_engine import evaluate, writer_lock
from tinysr.training.campaign_losses import VGGFeatures, feature_loss, patch_triplet
from tinysr.training.campaign_metrics import AlexLPIPS
from tinysr.training.quality_stopping import update_plateau
from tinysr.training.state import atomic_save

ARMS = ("ordinary", "qat", "distill", "distill_qat")


def load_model(path, device):
    """Load only a complete maintained inference checkpoint with an explicit scale"""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    config = saved["model_config"]
    model = generator(config).to(device)
    model.load_state_dict(saved["model_state"], strict=True)
    return model, config


def freeze(study, student, candidates, data, audit, vgg, updates=None):
    """Freeze checkpoint bytes and study settings without changing any old campaign"""
    study = Path(study).resolve()
    if (updates is not None and updates < 2) or study.exists():
        raise ValueError(
            "Use a new study directory; an optional update cap must be at least two"
        )
    rows = checked_rows(data, audit)
    if any(row["split"] not in ("train", "val") for row in rows):
        raise ValueError("Keep reserved test images outside the study")
    _, config = load_model(student, "cpu")
    if (
        config.get("architecture", "residual"),
        config["channels"],
        config["blocks"],
        config["scale"],
        config["input_size"],
    ) != ("residual", 64, 16, 8, 128):
        raise ValueError("Use the accepted residual C64/B16 8x student checkpoint")
    saved_student = torch.load(student, map_location="cpu", weights_only=True)
    if saved_student.get("objective") != "gan":
        raise ValueError("The accepted student must retain its GAN training identity")
    sources = [Path(student), *map(Path, candidates)]
    for path in sources[1:]:
        _, other = load_model(path, "cpu")
        if (other["scale"], other["input_size"]) != (8, 128):
            raise ValueError("Teachers must solve the same nominal 128-to-1024 task")
    study.mkdir(parents=True)
    inputs = study / "inputs"
    inputs.mkdir()
    records = []
    for index, path in enumerate(sources):
        target = inputs / ("student.pt" if index == 0 else f"teacher_{index}.pt")
        # atomic campaign publication makes the opened source inode stable during copying
        shutil.copyfile(path, target)
        records.append({"path": str(target), "sha256": sha256(target)})
    write_json(
        study / "study.json",
        {
            "schema": "tinysr.quality_study.v1",
            "student": records[0],
            "candidates": records[1:],
            "model": config,
            "data": str(Path(data).resolve()),
            "audit": str(Path(audit).resolve()),
            "vgg": str(Path(vgg).resolve()),
            "updates": updates,
            "seed": 1337,
            "batch_size": 2,
            "micro_batch": 1,
            "workers": 4,
            "learning_rate": 1e-5,
            "distillation_weight": 0.2,
            "pixel_weight": 1.0,
            "perceptual_weight": 1.0,
            "adversarial_weight": 0.1,
            "validate_every": 1000,
            "checkpoint_every": 100,
            "milestone_every": 5000,
            "observer_freeze": 1000
            if updates is None
            else min(1000, max(1, updates // 5)),
            "stopping": {
                "minimum_updates": 5000,
                "relative_improvement": 0.002,
                "lr_patience": 4,
                "stop_patience": 8,
                "lr_floor": 1.25e-6,
                "l1_limit": 1.05,
            },
            "teacher_l1_limit": 1.05,
            "weight_selection": "raw_finetuned",
            "source_origins": [str(p.resolve()) for p in sources],
        },
    )


def prepare_from_campaign(study, source_campaign, updates=None, candidates=None):
    """Reuse the original audit and assets while freezing the accepted small GAN"""
    source_campaign = Path(source_campaign).resolve()
    audit = source_campaign / "audit.json"
    data = json.loads(audit.read_text())["data"]
    student = source_campaign / "runs/small_8_gan/best_lpips.pt"
    if candidates is None:
        # include the separately continued dense model without changing either campaign
        candidates = [
            source_campaign / "runs" / node / "best_lpips.pt"
            for node in ("large_8_gan", "large_8_perceptual", "dense_8_gan")
        ] + [
            source_campaign.parent
            / "generative_dense_v2/runs/dense_8_gan/best_lpips.pt"
        ]
    candidates = list(dict.fromkeys(Path(p).resolve() for p in candidates))
    freeze(
        study,
        student,
        [p for p in candidates if p.is_file()],
        data,
        audit,
        source_campaign / "assets/vgg19.pth",
        updates,
    )


def read_study(study):
    study = Path(study)
    config = json.loads((study / "study.json").read_text())
    if config.get("schema") != "tinysr.quality_study.v1":
        raise ValueError("Unknown quality study")
    for item in [config["student"], *config["candidates"]]:
        if sha256(item["path"]) != item["sha256"]:
            raise ValueError("A frozen checkpoint changed")
    return config


def datasets(config):
    rows = checked_rows(config["data"], config["audit"])
    if any(r["split"] not in ("train", "val") for r in rows):
        raise ValueError(
            "Reserved test images cannot enter teacher selection or training"
        )
    make = lambda split, training: CampaignPairs(
        config["data"],
        [r for r in rows if r["split"] == split],
        config["model"]["scale"],
        config["model"]["input_size"],
        config["seed"],
        training,
    )
    return make("train", True), make("val", False)


def choose_teacher(rows, l1_limit=1.05):
    """Require lower perceptual distance in both input modes and bounded L1 regression"""
    baseline = rows[0]["metrics"]
    modes = [k[:-6] for k in baseline if k.endswith("_lpips")]
    if not modes:
        raise ValueError(
            "Teacher screening requires perceptual validation measurements"
        )
    eligible = [
        r
        for r in rows[1:]
        if all(
            r["metrics"][m + "_lpips"] < baseline[m + "_lpips"]
            and r["metrics"][m + "_l1"] <= baseline[m + "_l1"] * l1_limit
            for m in modes
        )
    ]
    return (
        min(eligible, key=lambda r: sum(r["metrics"][m + "_lpips"] for m in modes))
        if eligible
        else None
    )


def screen(study, device="cuda"):
    """Compare same-task validation outputs before trusting teacher size or architecture"""
    study, device = Path(study), select_device(device)
    config = read_study(study)
    with writer_lock(study / "screen.lock"):
        destination = study / "teacher.json"
        if destination.exists():
            raise FileExistsError(
                "Teacher selection is frozen; inspect the existing receipt"
            )
        _, validation = datasets(config)
        features = VGGFeatures(config["vgg"]).to(device).eval()
        metric = AlexLPIPS(Path(config["vgg"]).parent).to(device).eval()
        rows = []
        for index, item in enumerate([config["student"], *config["candidates"]]):
            model, _ = load_model(item["path"], device)
            metrics = evaluate(
                model.eval(),
                validation,
                features,
                metric,
                device,
                study / "teacher_review" / str(index),
                0,
                Event(),
            )
            rows.append({**item, "metrics": metrics})
            del model
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        selected = choose_teacher(rows, config["teacher_l1_limit"])
        write_json(
            destination,
            {
                "schema": "tinysr.teacher_screen.v1",
                "study_sha256": sha256(study / "study.json"),
                "validation_images": len(validation),
                "rows": rows,
                "selected": selected,
                "status": "selected_by_validation"
                if selected
                else "no_superior_teacher",
                "human_preference_established": False,
            },
        )
        print(
            f"Teacher screen: {'selected' if selected else 'no superior teacher; distillation remains blocked'}",
            flush=True,
        )


def public_metrics(output, config, arm, state):
    """Export numerical results while keeping paths, source hashes and images private"""
    record = {
        "schema": "tinysr.quality_metrics.v1",
        "arm": arm,
        "model": config["model"],
        "update_cap": config["updates"],
        "stopping_policy": config.get("stopping"),
        "step": state["step"],
        "status": state["status"],
        "history": state["history"],
        "training_seconds": state["training_seconds"],
        "best_step": state.get("best_step"),
        "improved_over_frozen": state.get("improved_over_frozen", False),
        "quantization": "qat" if "qat" in arm else "ptq_after_training",
        "weight_selection": "raw_finetuned",
        "camera_performance_measured": False,
    }
    temp = output / "metrics_only.tmp"
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("metrics.json", json.dumps(record, allow_nan=False, indent=2))
    temp.replace(output / "metrics_only.zip")


def train(
    study,
    arm,
    device="cuda",
    stop_after=None,
    features_factory=VGGFeatures,
    metric_factory=AlexLPIPS,
):
    """Train one arm with identical sampling and resumable generator/discriminator state"""
    if arm not in ARMS:
        raise ValueError("Unknown study arm")
    study, device = Path(study), select_device(device)
    config = read_study(study)
    output = study / "runs" / arm
    output.parent.mkdir(exist_ok=True)
    with writer_lock(output.with_suffix(".lock")):
        output.mkdir(exist_ok=True)
        pause, previous = Event(), {}
        for name in ("SIGUSR1", "SIGTERM", "SIGINT"):
            sig = getattr(signal, name, None)
            if sig is not None:
                previous[sig] = signal.signal(sig, lambda *_: pause.set())
        try:
            return _train(
                study,
                output,
                config,
                arm,
                device,
                pause,
                stop_after,
                features_factory,
                metric_factory,
            )
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def _train(
    study, output, cfg, arm, device, pause, stop_after, features_factory, metric_factory
):
    torch.manual_seed(cfg["seed"])
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(cfg["seed"])
        torch.backends.cudnn.benchmark = False
    training, validation = datasets(cfg)
    model, _ = load_model(cfg["student"]["path"], device)
    qat = QuantizedStudent(model, cfg["model"]).to(device) if "qat" in arm else None
    active = qat or model
    teacher = None
    teacher_hash = None
    if "distill" in arm:
        proof = json.loads((study / "teacher.json").read_text())
        if (
            proof["study_sha256"] != sha256(study / "study.json")
            or proof["selected"] is None
        ):
            raise ValueError(
                "Distillation requires a superior same-task teacher from this study's screen"
            )
        selected = proof["selected"]
        teacher_hash = sha256(selected["path"])
        if teacher_hash != selected["sha256"]:
            raise ValueError("The selected frozen teacher changed")
        teacher, _ = load_model(selected["path"], device)
        teacher.eval().requires_grad_(False)
    # reset after constructing the teacher so every arm starts with the same critic
    torch.manual_seed(cfg["seed"])
    disc = PatchDiscriminator(32).to(device)
    features = features_factory(cfg["vgg"]).to(device).eval()
    metric = metric_factory(Path(cfg["vgg"]).parent).to(device).eval()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["learning_rate"], betas=(0.9, 0.99)
    )
    d_optimizer = torch.optim.Adam(
        disc.parameters(), lr=cfg["learning_rate"], betas=(0.9, 0.99)
    )
    files = [
        Path(__file__),
        Path(__file__).parents[1] / "models/quality_quantization.py",
        Path(__file__).parents[1] / "models/quality_core.py",
        Path(__file__).parents[1] / "models/face_sr.py",
        Path(__file__).parents[1] / "models/generative.py",
        *[
            Path(__file__).parent / name
            for name in (
                "campaign_data.py",
                "campaign_losses.py",
                "campaign_metrics.py",
                "campaign_engine.py",
                "state.py",
                "quality_stopping.py",
            )
        ],
    ]
    identity = {
        "study": sha256(study / "study.json"),
        "arm": arm,
        "teacher": teacher_hash,
        "audit": sha256(cfg["audit"]),
        "pairs": sha256(Path(cfg["data"]) / "pairs.json"),
        "assets": {p.name: sha256(p) for p in Path(cfg["vgg"]).parent.glob("*.pth")},
        "code": {p.name: sha256(p) for p in files},
        "torch": str(torch.__version__),
        "device_kind": device.split(":")[0],
    }
    last = output / "last.pt"
    state = {
        "step": 0,
        "epoch": 0,
        "history": [],
        "status": "training",
        "training_seconds": 0.0,
    }
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError(
                "Resume identity changed; retain the frozen study code and inputs"
            )
        active.load_state_dict(saved["active"], strict=True)
        disc.load_state_dict(saved["disc"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        d_optimizer.load_state_dict(saved["d_optimizer"])
        state = saved["state"]
        torch.set_rng_state(saved["rng"])
        if device.startswith("cuda"):
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
    elif qat:
        # collect a shared, deterministic training-only calibration before enabling rounding
        qat.configure(observe=True, enabled=False)
        with torch.no_grad():
            for index in range(min(32, len(training))):
                low, base, _ = [x[None].to(device) for x in training[index, 0, "train"]]
                qat(low, base)
    if state["status"] in ("complete", "plateau"):
        return 0
    per_epoch = len(training) // cfg["batch_size"]
    if per_epoch < 1:
        raise ValueError("Insufficient training images for the effective batch")

    def checkpoint(best=False):
        atomic_save(
            last,
            {
                "identity": identity,
                "active": active.state_dict(),
                "disc": disc.state_dict(),
                "optimizer": optimizer.state_dict(),
                "d_optimizer": d_optimizer.state_dict(),
                "state": state,
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all()
                if device.startswith("cuda")
                else [],
            },
        )
        inference = {
            "schema": "tinysr.generator.v1",
            "model_config": cfg["model"],
            "model_state": model.state_dict(),
            "step": state["step"],
            "arm": arm,
            "objective": "gan",
            "weight_selection": "raw_finetuned",
        }
        if qat:
            inference["qat_ranges"] = qat.export_ranges()
        atomic_save(output / "latest.pt", inference)
        if best:
            atomic_save(output / "best.pt", inference)
        if state["step"] and state["step"] % cfg.get("milestone_every", 5000) == 0:
            # shared update checkpoints permit comparison at exactly equal training exposure
            folder = output / "milestones"
            folder.mkdir(exist_ok=True)
            atomic_save(folder / f"step_{state['step']:09}.pt", inference)
        public_metrics(output, cfg, arm, state)
        write_json(
            output / "progress.json", {k: v for k, v in state.items() if k != "history"}
        )

    # validation cannot consume the training RNG, including after an interrupted validation
    def validate():
        if qat:
            qat.configure(observe=False)
        rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if device.startswith("cuda") else []
        measurements = evaluate(
            (model if state["step"] == 0 else active).eval(),
            validation,
            features,
            metric,
            device,
            output,
            state["step"],
            pause,
        )
        torch.set_rng_state(rng)
        if cuda_rng:
            torch.cuda.set_rng_state_all(cuda_rng)
        if measurements is None:
            return False
        state["history"].append({"step": state["step"], **measurements})
        decision = update_plateau(state, cfg, measurements)
        for opt in (optimizer, d_optimizer):
            for group in opt.param_groups:
                group["lr"] = state["learning_rate"]
        print(
            f"{arm}: validation {state['step']:,} LPIPS={state['validation_lpips']:.6f} "
            f"LR={state['learning_rate']:.7g} decision={decision}",
            flush=True,
        )
        checkpoint(best=state.get("best_step") == state["step"])
        return True

    checkpoint()
    while True:
        needed = state["step"] % cfg["validate_every"] == 0 or (
            cfg["updates"] is not None and state["step"] == cfg["updates"]
        )
        if needed and (
            not state["history"] or state["history"][-1]["step"] != state["step"]
        ):
            if not validate():
                state["status"] = "paused"
                checkpoint()
                return 75
            checkpoint()
        if state["status"] == "plateau":
            checkpoint()
            return 0
        if cfg["updates"] is not None and state["step"] >= cfg["updates"]:
            state["status"] = "complete"
            checkpoint()
            return 0
        if (
            pause.is_set()
            or (output / "stop.request").exists()
            or (stop_after is not None and state["step"] >= stop_after)
        ):
            state["status"] = "paused"
            checkpoint()
            return 75
        state["status"] = "training"
        epoch, start = divmod(state["step"], per_epoch)
        loader = iter(
            training_loader(
                training,
                epoch,
                start,
                cfg["batch_size"],
                cfg["micro_batch"],
                cfg["workers"],
            )
        )
        while state["step"] // per_epoch == epoch and (
            cfg["updates"] is None or state["step"] < cfg["updates"]
        ):
            began = time.monotonic()
            if qat:
                qat.configure(observe=state["step"] < cfg["observer_freeze"])
            active.train()
            disc.train().requires_grad_(True)
            optimizer.zero_grad(set_to_none=True)
            d_optimizer.zero_grad(set_to_none=True)
            loss_total = 0.0
            for _ in range(cfg["batch_size"] // cfg["micro_batch"]):
                low, base, high = [v.to(device) for v in next(loader)]
                prediction = active(low, base)
                pp, hp, bp = patch_triplet(prediction, high, base)
                disc.train().requires_grad_(True)
                d_loss = (
                    F.relu(1 - disc(hp, bp)).mean()
                    + F.relu(1 + disc(pp.detach(), bp)).mean()
                )
                (d_loss * cfg["micro_batch"] / cfg["batch_size"]).backward()
                # match the maintained GAN path by freezing spectral statistics for generator feedback
                disc.eval().requires_grad_(False)
                perceptual = feature_loss(features, prediction, high, pp, hp)
                adversarial = -disc(pp, bp).mean()
                kd = prediction.new_zeros(())
                if teacher:
                    with torch.no_grad():
                        target = teacher(low, base)
                    kd = F.l1_loss(prediction, target)
                ramp = min(1.0, (state["step"] + 1) / 500)
                loss = (
                    cfg["pixel_weight"] * F.l1_loss(prediction, high)
                    + cfg["perceptual_weight"] * perceptual
                    + cfg["adversarial_weight"] * ramp * adversarial
                    + cfg["distillation_weight"] * kd
                )
                if not torch.isfinite(loss) or not torch.isfinite(d_loss):
                    raise ValueError(
                        "Nonfinite loss; retain the last complete checkpoint"
                    )
                (loss * cfg["micro_batch"] / cfg["batch_size"]).backward()
                loss_total += (
                    float(loss.detach()) * cfg["micro_batch"] / cfg["batch_size"]
                )
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1, error_if_nonfinite=True
            )
            torch.nn.utils.clip_grad_norm_(
                disc.parameters(), 10, error_if_nonfinite=True
            )
            optimizer.step()
            d_optimizer.step()
            state["step"] += 1
            state["epoch"] = state["step"] // per_epoch
            state["training_seconds"] += time.monotonic() - began
            if state["step"] % 25 == 0:
                print(
                    f"{arm}: update {state['step']:,} loss={loss_total:.7f} "
                    f"LR={optimizer.param_groups[0]['lr']:.7g}",
                    flush=True,
                )
            if state["step"] % cfg["checkpoint_every"] == 0:
                checkpoint()
            if (
                pause.is_set()
                or (output / "stop.request").exists()
                or (stop_after is not None and state["step"] >= stop_after)
                or state["step"] % cfg["validate_every"] == 0
            ):
                break


def status(study):
    """Read small progress records without loading checkpoints onto the login node"""
    study = Path(study)
    teacher = study / "teacher.json"
    report = {
        "teacher": json.loads(teacher.read_text())["status"]
        if teacher.exists()
        else "awaiting_screen",
        "arms": [],
    }
    for arm in ARMS:
        path = study / "runs" / arm / "progress.json"
        report["arms"].append(
            {
                "arm": arm,
                **(
                    json.loads(path.read_text())
                    if path.exists()
                    else {"status": "not_started"}
                ),
            }
        )
    print(json.dumps(report, indent=2))
    return report


def common(study):
    """Freeze the largest shared update for a comparison with equal training exposure"""
    study = Path(study)
    cfg = read_study(study)
    available = []
    for arm in ARMS:
        folder = study / "runs" / arm
        progress = json.loads((folder / "progress.json").read_text())
        if progress["status"] not in ("complete", "plateau", "paused"):
            raise ValueError("Wait for completion or pause all arms before selection")
        available.append(
            {
                int(p.stem.split("_")[1]): p
                for p in (folder / "milestones").glob("step_*.pt")
            }
        )
    shared = set.intersection(*(set(record) for record in available))
    shared = {step for step in shared if step >= cfg["observer_freeze"]}
    if not shared:
        raise ValueError("No shared post-calibration milestone is available yet")
    step = max(shared)
    record = {
        "schema": "tinysr.quality_matched_update.v1",
        "step": step,
        "models": {
            arm: {"path": str(paths[step]), "sha256": sha256(paths[step])}
            for arm, paths in zip(ARMS, available)
        },
    }
    write_json(study / "comparison.json", record)
    print(json.dumps(record, indent=2))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prepare = sub.add_parser("freeze")
    for name in ("study", "student", "data", "audit", "vgg"):
        prepare.add_argument("--" + name, type=Path, required=True)
    prepare.add_argument("--candidates", type=Path, nargs="*", default=[])
    prepare.add_argument("--updates", type=int, help="optional explicit smoke-test cap")
    automatic = sub.add_parser("prepare-campaign")
    automatic.add_argument("--study", type=Path, required=True)
    automatic.add_argument("--source-campaign", type=Path, required=True)
    automatic.add_argument(
        "--updates", type=int, help="optional explicit smoke-test cap"
    )
    automatic.add_argument("--candidates", type=Path, nargs="+")
    selection = sub.add_parser("screen")
    selection.add_argument("--study", type=Path, required=True)
    selection.add_argument("--device", default="cuda")
    run = sub.add_parser("train")
    run.add_argument("--study", type=Path, required=True)
    run.add_argument("--arm", choices=ARMS, required=True)
    run.add_argument("--device", default="cuda")
    for action in ("status", "common"):
        entry = sub.add_parser(action)
        entry.add_argument("--study", type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop("action")
    result = {
        "freeze": freeze,
        "prepare-campaign": prepare_from_campaign,
        "screen": screen,
        "train": train,
        "status": status,
        "common": common,
    }[action](**args)
    return result if isinstance(result, int) else 0


if __name__ == "__main__":
    raise SystemExit(main())
