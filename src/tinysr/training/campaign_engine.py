"""Resumable single-GPU training with separate reconstruction and GAN phases"""

from contextlib import contextmanager
from copy import deepcopy
import json
import math
from pathlib import Path
import signal
import shutil
import time
from threading import Event
import zipfile

import torch
from torch.nn import functional as F
from PIL import Image, ImageDraw

from tinysr.common.device import select_device
from tinysr.common.io import sha256, write_json
from tinysr.models.generative import generator, initialize, PatchDiscriminator
from tinysr.training.state import atomic_save
from .campaign_data import CampaignPairs, checked_rows, training_loader
from .campaign_losses import VGGFeatures, patch_triplet, feature_loss
from .campaign_metrics import AlexLPIPS, ASSETS
from .campaign_progress import publish, trends, validation_progress


@torch.no_grad()
def update_ema(averaged, model, decay):
    """Average generator weights while copying any non-floating buffers exactly"""
    current = model.state_dict()
    for name, value in averaged.state_dict().items():
        source = current[name]
        if value.is_floating_point():
            value.mul_(decay).add_(source, alpha=1 - decay)
        else:
            value.copy_(source)


def objective_lr(config, completed_updates):
    """Use the documented BasicSR milestone schedule without resetting on resume"""
    halvings = sum(
        completed_updates >= milestone for milestone in config["lr_milestones"]
    )
    return max(
        config["minimum_learning_rate"],
        config["learning_rate"] * config["lr_gamma"] ** halvings,
    )


@contextmanager
def writer_lock(path):
    """Use an operating-system lock that is released even after a killed process"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if hasattr(signal, "SIGUSR1"):
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            stream.seek(0)
            if hasattr(signal, "SIGUSR1"):
                fcntl.flock(stream, fcntl.LOCK_UN)
            else:
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def inference_state(model, config, state):
    """Keep inference artifacts independent of optimizer and discriminator state"""
    result = {
        "schema": "tinysr.generator.v1",
        "model_config": config["model"],
        "model_state": model.state_dict(),
        "epoch": state["epoch"],
        "step": state["step"],
        "objective": config["objective"],
        "seed": config["seed"],
        "weight_selection": "ema",
        "ema_decay": config["ema_decay"],
    }
    if config.get("identity_training"):
        from .campaign_identity import public_config

        result["identity_training"] = public_config(config["identity_training"])
    return result


def export(output, config, state):
    """Publish a bounded numeric allowlist without images, paths or input hashes"""
    history = [
        {k: v for k, v in row.items() if isinstance(v, (int, float))}
        for row in state["history"]
    ]
    record = {
        "schema": "tinysr.campaign_metrics.v1",
        "model": config["model"],
        "objective": config["objective"],
        "stage": config["stage"],
        "seed": config["seed"],
        "status": state["status"],
        "epoch": state["epoch"],
        "step": state["step"],
        "loss_weights": config["loss_weights"],
        "history": history,
        "training_seconds": state["training_seconds"],
        "validation_trends": trends(state["history"]),
        "steps_per_epoch": state.get("steps_per_epoch"),
        "schedule_epochs": config["schedule_epochs"],
        "total_updates": config["total_updates"],
        "ema_decay": config["ema_decay"],
        "batch_size": config["batch_size"],
        "lpips_version": "alex_0.1",
        "hardware_execution": "desktop_or_cluster",
        "camera_performance_measured": False,
    }
    if config.get("identity_training"):
        from .campaign_identity import public_config

        record["identity_training"] = public_config(config["identity_training"])
        record["initialization_step"] = state["initialization_step"]
    temporary = Path(output) / "metrics_only.tmp"
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            zipfile.ZipInfo("metrics.json"),
            json.dumps(record, allow_nan=False, indent=2),
        )
    temporary.replace(Path(output) / "metrics_only.zip")


def evaluate(
    model,
    dataset,
    features,
    perceptual_metric,
    device,
    output,
    epoch,
    pause,
    feedback=None,
):
    """Evaluate fixed validation-only inputs and save a few local labeled panels"""
    model.eval()
    totals = {}
    modes = ["direct", "two_step"] if dataset.scale == 8 else ["direct"]
    with torch.inference_mode():
        for mode in modes:
            records = []
            for index in range(len(dataset)):
                if pause.is_set() or (Path(output) / "stop.request").exists():
                    return None
                low, base, high = [v[None].to(device) for v in dataset[index, 0, mode]]
                prediction = model(low, base).clamp(0, 1)
                pp, hp, _ = patch_triplet(prediction, high, base, random=False)
                mse = float(F.mse_loss(prediction, high))
                original_control = base
                if mode == "two_step":
                    hr = Image.fromarray(
                        high[0].mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
                    )
                    control = hr.resize(
                        (dataset.size * 2,) * 2, Image.Resampling.BICUBIC
                    ).resize(hr.size, Image.Resampling.BICUBIC)
                    import numpy as np

                    original_control = (
                        torch.from_numpy(np.asarray(control).transpose(2, 0, 1).copy())
                        .float()[None]
                        .to(device)
                        / 255
                    )
                records.append(
                    {
                        "bicubic_l1": float(F.l1_loss(base, high)),
                        "original_enlarged_l1": float(
                            F.l1_loss(original_control, high)
                        ),
                        "l1": float(F.l1_loss(prediction, high)),
                        "psnr": -10 * math.log10(max(mse, 1e-12)),
                        "feature": float(
                            feature_loss(features, prediction, high, pp, hp)
                        ),
                        "lpips": float(perceptual_metric(prediction, high)),
                    }
                )
                if feedback is not None:
                    records[-1].update(
                        feedback.measure(prediction, low, base, high, (index, mode))
                    )
                if index < 3:
                    images = [
                        Image.fromarray(
                            v[0].mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
                        )
                        for v in (base, prediction, high)
                    ]
                    side = images[0].width
                    sheet = Image.new("RGB", (side * 3, side + 24), "white")
                    draw = ImageDraw.Draw(sheet)
                    for column, (label, image) in enumerate(
                        zip(("Bicubic", "Model", "HR reference"), images)
                    ):
                        draw.text((column * side + 3, 3), label, fill="black")
                        sheet.paste(image, (column * side, 24))
                    folder = (
                        Path(output) / "local_only" / "review" / f"epoch_{epoch:03}"
                    )
                    folder.mkdir(parents=True, exist_ok=True)
                    sheet.save(folder / f"{mode}_{index + 1:03}.png")
                if index % 25 == 0:
                    validation_progress(output, mode, index + 1, len(dataset))
                    print(f"Validation {mode} {index + 1}/{len(dataset)}", flush=True)
            for key in records[0]:
                totals[f"{mode}_{key}"] = sum(row[key] for row in records) / len(
                    records
                )
            if feedback is not None:
                # retain paired face scores locally for confidence intervals and review
                write_json(
                    Path(output)
                    / "local_only"
                    / "identity"
                    / f"epoch_{epoch:03}_{mode}.json",
                    [
                        {"id": int(dataset.rows[i]["id"]), **row}
                        for i, row in enumerate(records)
                    ],
                )
    return totals


def run(
    config,
    data,
    audit,
    output,
    vgg,
    parent=None,
    device="cuda",
    until_epoch=None,
    stop_after_updates=None,
    features_factory=VGGFeatures,
    metrics_factory=AlexLPIPS,
    open_ended=False,
    resume_from=None,
    feedback_factory=None,
):
    """Train until the requested epoch, a warmup plateau, or a resumable pause"""
    output = Path(output)
    with writer_lock(output.with_suffix(".lock")):
        pause = Event()
        previous = {}
        received = []

        def stop(signum, frame):
            """Save a resumable pause instead of labeling a wall-time limit as completion"""
            received.append(signum)
            pause.set()

        for name in ("SIGUSR1", "SIGTERM", "SIGINT"):
            sig = getattr(signal, name, None)
            if sig is not None:
                previous[sig] = signal.signal(sig, stop)
        try:
            code = _execute(
                config,
                data,
                audit,
                output,
                vgg,
                parent,
                device,
                until_epoch,
                stop_after_updates,
                features_factory,
                metrics_factory,
                pause,
                open_ended,
                resume_from,
                feedback_factory,
            )
            return (
                130
                if code == 75
                and received
                and received[-1] != getattr(signal, "SIGUSR1", None)
                else code
            )
        except Exception as error:
            progress = output / "progress.json"
            if progress.exists():
                document = json.loads(progress.read_text())
                document.update(
                    status="failed",
                    error_type=type(error).__name__,
                    updated_unix=time.time(),
                )
                write_json(progress, document)
            raise
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def _execute(
    cfg,
    data,
    audit,
    output,
    vgg,
    parent,
    device,
    until_epoch,
    stop_after_updates,
    features_factory,
    metrics_factory,
    pause,
    open_ended=False,
    resume_from=None,
    feedback_factory=None,
):
    """Train one identified node with saved optimizer, EMA and sample-position state"""
    if open_ended and (until_epoch is not None or cfg["stage"] == "warm"):
        raise ValueError(
            "Open-ended mode applies to objective runs without an epoch limit"
        )
    rows = checked_rows(data, audit)
    training_rows = [r for r in rows if r["split"] == "train"]
    validation_rows = [r for r in rows if r["split"] == "val"]
    effective, micro = cfg["batch_size"], cfg["micro_batch"]
    if effective % micro or len(training_rows) < effective or not validation_rows:
        raise ValueError("Invalid effective batch, microbatch or dataset membership")
    if cfg["objective"] not in ("pixel", "perceptual", "gan"):
        raise ValueError("Unknown training objective")
    weights = cfg["loss_weights"]
    if (
        weights["pixel"] <= 0
        or (cfg["objective"] != "pixel" and weights["perceptual"] <= 0)
        or (cfg["objective"] == "gan" and weights["adversarial"] <= 0)
    ):
        raise ValueError("The named objective requires positive feedback weights")
    device = select_device(device)
    torch.manual_seed(cfg["seed"])
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(cfg["seed"])
        torch.backends.cudnn.benchmark = False
    model = generator(cfg["model"]).to(device)
    discriminator = (
        PatchDiscriminator(cfg["discriminator_width"]).to(device)
        if cfg["objective"] == "gan"
        else None
    )
    features = features_factory(vgg).to(device).eval()
    perceptual_metric = metrics_factory(Path(vgg).parent).to(device).eval()
    feedback = None
    if cfg.get("identity_training"):
        from .campaign_identity import IdentityFeedback

        feedback = (feedback_factory or IdentityFeedback)(
            cfg["identity_training"], device
        )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["learning_rate"], betas=(0.9, 0.99)
    )
    d_optimizer = (
        torch.optim.Adam(
            discriminator.parameters(), lr=cfg["learning_rate"], betas=(0.9, 0.99)
        )
        if discriminator
        else None
    )
    code = {p.name: sha256(p) for p in Path(__file__).parent.glob("campaign*.py")}
    for p in (
        Path(__file__).parents[1] / "models/generative.py",
        Path(__file__).parents[1] / "models/face_sr.py",
    ):
        code[p.name] = sha256(p)
    identity = {
        "config": cfg,
        "pairs": sha256(Path(data) / "pairs.json"),
        "audit": sha256(audit),
        "vgg": sha256(vgg),
        "parent": sha256(parent) if parent else None,
        "metric_assets": {
            name: sha256(Path(vgg).parent / name)
            for name in ASSETS
            if (Path(vgg).parent / name).exists()
        },
        "code": code,
        "torch": str(torch.__version__),
        "device_kind": device.split(":")[0],
    }
    last = output / "last.pt"
    state = {
        "step": 0,
        "epoch": 0,
        "status": "running",
        "history": [],
        "best_l1": float("inf"),
        "best_feature": float("inf"),
        "best_lpips": float("inf"),
        "anchor": float("inf"),
        "bad": 0,
        "learning_rate": cfg["learning_rate"],
        "training_seconds": 0.0,
        "epoch_sums": {},
        "epoch_batches": 0,
    }
    # verified legacy files differ only in formatting, docstrings and an unused import
    legacy_generator_hashes = {
        "face_sr.py": "dfe1b67219a0e58380b7f0152639df17abe80843cd793d8cf60493bdbe3f2c75",
        "generative.py": "6ebd2a081b338dbbb7186b9605424fe7746dd846a6220063cf88c98af47c29b2",
    }
    importing = resume_from is not None and not last.exists()
    if importing and output.exists():
        receipt = output / "import.json"
        if not receipt.exists() or json.loads(receipt.read_text())[
            "source_sha256"
        ] != sha256(resume_from):
            raise FileExistsError(
                "Import a completed checkpoint into a new output directory"
            )
    if importing or last.exists():
        saved = torch.load(
            resume_from if importing else last, map_location="cpu", weights_only=True
        )
        previous_identity = saved["identity"]
        if importing:
            # explicit migration permits trainer changes while preserving the experiment
            expected = {k: v for k, v in identity.items() if k != "code"}
            observed = {k: v for k, v in previous_identity.items() if k != "code"}
            if expected != observed or any(
                previous_identity["code"].get(name)
                not in (code[name], legacy_generator_hashes[name])
                for name in ("generative.py", "face_sr.py")
            ):
                raise ValueError(
                    "Imported checkpoint has incompatible experiment identity"
                )
            if saved["state"]["status"] != "schedule_complete":
                raise ValueError("Import only a completed objective schedule")
            output.mkdir(parents=True, exist_ok=True)
            write_json(
                output / "import.json",
                {
                    "source_sha256": sha256(resume_from),
                    "source_identity": previous_identity,
                    "source_step": saved["state"]["step"],
                },
            )
            write_json(output / "identity.json", identity)
            for name in ("best_l1.pt", "best_feature.pt", "best_lpips.pt"):
                best = Path(resume_from).parent / name
                if best.exists():
                    shutil.copyfile(best, output / name)
            write_json(output / "history.json", saved["state"]["history"])
        elif previous_identity != identity:
            raise ValueError(
                "Resume identity changed; keep the original config, data, parent, assets and code"
            )
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        if discriminator:
            discriminator.load_state_dict(saved["discriminator"], strict=True)
            d_optimizer.load_state_dict(saved["d_optimizer"])
        state = saved["state"]
        torch.set_rng_state(saved["rng"])
        if device.startswith("cuda"):
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
    else:
        if output.exists():
            raise FileExistsError(
                "Output exists without last.pt; inspect it before retrying"
            )
        if parent:
            initialize(model, cfg["model"], parent)
        if feedback is not None:
            # a new identity objective forks weights, never resumes an old objective's counters
            fork = torch.load(
                cfg["identity_training"]["checkpoint"],
                map_location="cpu",
                weights_only=True,
            )
            previous = fork["identity"]
            if (
                previous["config"]["model"] != cfg["model"]
                or previous["config"]["objective"] != "gan"
                or any(previous[k] != identity[k] for k in ("pairs", "audit", "vgg"))
                or fork["state"]["status"] != "schedule_complete"
            ):
                raise ValueError(
                    "Identity fine-tuning requires a matching completed GAN and dataset"
                )
            model.load_state_dict(fork["model"], strict=True)
            discriminator.load_state_dict(fork["discriminator"], strict=True)
            state["initialization_step"] = fork["state"]["step"]
        output.mkdir(parents=True)
        write_json(output / "identity.json", identity)
        # discriminator construction must not change the matched branches' patch stream
        torch.manual_seed(cfg["seed"])
        if device.startswith("cuda"):
            torch.cuda.manual_seed_all(cfg["seed"])
    averaged = deepcopy(model).eval().requires_grad_(False)
    if importing or last.exists():
        averaged.load_state_dict(saved["ema"], strict=True)
    elif feedback is not None:
        averaged.load_state_dict(fork["ema"], strict=True)
        del fork
    training_class = CampaignPairs
    if feedback is not None and cfg["identity_training"]["method"] == "shuffled":
        from .campaign_identity import ShuffledPairs

        training_class = ShuffledPairs
    training = training_class(
        data, training_rows, cfg["model"]["scale"], cfg["input_size"], cfg["seed"], True
    )
    validation = CampaignPairs(
        data, validation_rows, cfg["model"]["scale"], cfg["input_size"], cfg["seed"]
    )
    per_epoch = len(training) // effective
    state["steps_per_epoch"] = per_epoch
    accumulation = effective // micro
    session_started = time.monotonic()
    session_step = state["step"]

    def report(phase, **details):
        elapsed = time.monotonic() - session_started
        rate = (state["step"] - session_step) / elapsed if elapsed > 0 else 0.0
        publish(
            output,
            cfg,
            state,
            phase,
            open_ended,
            session_elapsed_seconds=elapsed,
            session_updates_per_second=rate,
            **details,
        )

    report("starting")
    request = output / "stop.request"

    def requested_stop():
        # a user stop returns success so the Slurm wrapper does not requeue it
        if request.exists():
            state["status"] = "stopped_by_request"
            checkpoint()
            report("stopped_by_request")
            return True
        return False

    def save_pause():
        if requested_stop():
            return 0
        checkpoint()
        report("paused")
        return 75

    print(
        json.dumps(
            {
                "stage": cfg["stage"],
                "objective": cfg["objective"],
                "model": cfg["model"],
                "loss_weights": cfg["loss_weights"],
                "steps_per_epoch": per_epoch,
                "schedule_epochs": cfg["schedule_epochs"],
                "total_updates": cfg["total_updates"],
                "resume_step": state["step"],
            }
        ),
        flush=True,
    )

    def checkpoint():
        """Publish the complete resume state before updating inference derivatives"""
        saved = {
            "identity": identity,
            "model": model.state_dict(),
            "ema": averaged.state_dict(),
            "optimizer": optimizer.state_dict(),
            "discriminator": discriminator.state_dict() if discriminator else None,
            "d_optimizer": d_optimizer.state_dict() if discriminator else None,
            "state": state,
            "rng": torch.get_rng_state(),
            "cuda_rng": (
                torch.cuda.get_rng_state_all() if device.startswith("cuda") else []
            ),
        }
        atomic_save(last, saved)
        atomic_save(output / "latest.pt", inference_state(averaged, cfg, state))
        export(output, cfg, state)

    def record_validation():
        """Evaluate a completed epoch and update each separately named best checkpoint"""
        report("validating")
        metrics = evaluate(
            averaged,
            validation,
            features,
            perceptual_metric,
            device,
            output,
            state["epoch"],
            pause,
            **({"feedback": feedback} if feedback is not None else {}),
        )
        if metrics is None:
            return False
        row = {
            "epoch": state["epoch"],
            "step": state["step"],
            "learning_rate": state["learning_rate"],
            **metrics,
        }
        if state["epoch_batches"]:
            row.update(
                {
                    f"train_{k}": (
                        v if k.endswith("_gradient") else v / state["epoch_batches"]
                    )
                    for k, v in state["epoch_sums"].items()
                }
            )
        state["history"].append(row)
        if metrics["direct_l1"] < state["best_l1"]:
            state["best_l1"] = metrics["direct_l1"]
            atomic_save(output / "best_l1.pt", inference_state(averaged, cfg, state))
        if metrics["direct_feature"] < state["best_feature"]:
            state["best_feature"] = metrics["direct_feature"]
            atomic_save(
                output / "best_feature.pt", inference_state(averaged, cfg, state)
            )
        if metrics["direct_lpips"] < state["best_lpips"]:
            state["best_lpips"] = metrics["direct_lpips"]
            atomic_save(output / "best_lpips.pt", inference_state(averaged, cfg, state))
        if feedback is not None:
            if metrics["direct_identity_cosine"] > state.get(
                "best_identity", -math.inf
            ):
                state["best_identity"] = metrics["direct_identity_cosine"]
                atomic_save(
                    output / "best_identity.pt", inference_state(averaged, cfg, state)
                )
        atomic_save(
            output / "snapshots" / f"epoch_{state['epoch']:03}.pt",
            inference_state(averaged, cfg, state),
        )
        state["epoch_sums"], state["epoch_batches"] = {}, 0
        write_json(output / "history.json", state["history"])
        if feedback is not None:
            from .campaign_identity import prune_reviews

            prune_reviews(output, state["history"])
        print(json.dumps(row), flush=True)
        print("Validation review " + json.dumps(trends(state["history"])), flush=True)
        report("running")
        return True

    if requested_stop():
        return 0
    if not state["history"]:
        checkpoint()
        if not record_validation():
            return save_pause()
        state["anchor"] = state["best_l1"]
        checkpoint()
    default_target = cfg["schedule_epochs"] or (
        math.inf
        if cfg["stage"] == "warm"
        else math.ceil(cfg["total_updates"] / per_epoch)
    )
    target = (
        math.inf
        if open_ended
        else until_epoch if until_epoch is not None else default_target
    )
    if target < 1:
        raise ValueError("Epoch target must be positive")
    # a later request can continue a completed objective run at the scheduled LR floor
    if (
        state["status"] in ("schedule_complete", "stopped_by_request")
        and cfg["stage"] != "warm"
        and state["epoch"] < target
    ):
        state["status"] = "running"
    if state["status"] in ("schedule_complete", "warm_plateau", "warm_ceiling"):
        if cfg["stage"] == "warm" and not (output / "ready.pt").exists():
            atomic_save(
                output / "ready.pt",
                torch.load(
                    output / "best_l1.pt", map_location="cpu", weights_only=True
                ),
            )
        report(state["status"])
        return 0
    checkpoint()
    report("running")
    while state["epoch"] < target:
        epoch = state["epoch"]
        start = state["step"] - epoch * per_epoch
        if start < per_epoch:
            loader = iter(
                training_loader(
                    training, epoch, start, effective, micro, cfg["workers"]
                )
            )
            while state["step"] < (epoch + 1) * per_epoch:
                if requested_stop():
                    return 0
                if pause.is_set():
                    return save_pause()
                began = time.monotonic()
                model.train()
                if cfg["stage"] != "warm":
                    state["learning_rate"] = objective_lr(cfg, state["step"])
                    for opt in (optimizer, d_optimizer):
                        if opt:
                            for group in opt.param_groups:
                                group["lr"] = state["learning_rate"]
                optimizer.zero_grad(set_to_none=True)
                if discriminator:
                    discriminator.train()
                    d_optimizer.zero_grad(set_to_none=True)
                    discriminator.requires_grad_(True)
                totals = {
                    "pixel": 0.0,
                    "perceptual": 0.0,
                    "adversarial": 0.0,
                    "discriminator": 0.0,
                }
                for _ in range(accumulation):
                    batch = [v.to(device, non_blocking=True) for v in next(loader)]
                    low, base, high = batch[:3]
                    prediction = model(low, base)
                    pp, hp, bp = patch_triplet(
                        prediction, high, base, cfg["patch_size"]
                    )
                    pixel = F.l1_loss(prediction, high)
                    perceptual = (
                        feature_loss(features, prediction, high, pp, hp)
                        if cfg["objective"] != "pixel"
                        else pixel.new_zeros(())
                    )
                    adv = pixel.new_zeros(())
                    d_loss = pixel.new_zeros(())
                    if discriminator:
                        discriminator.requires_grad_(True)
                        discriminator.train()
                        real = discriminator(hp, bp)
                        fake = discriminator(pp.detach(), bp)
                        d_loss = F.relu(1 - real).mean() + F.relu(1 + fake).mean()
                        if not torch.isfinite(d_loss):
                            raise ValueError(
                                "Nonfinite discriminator loss; keep last complete checkpoint"
                            )
                        (d_loss / accumulation).backward()
                        # generator gradients flow through the critic, but never update its weights
                        discriminator.requires_grad_(False)
                        discriminator.eval()
                        adv = -discriminator(pp, bp).mean()
                    ramp = min(
                        1.0,
                        (state["step"] + 1)
                        / max(1, cfg["adversarial_ramp_epochs"] * per_epoch),
                    )
                    weights = cfg["loss_weights"]
                    loss = (
                        weights["pixel"] * pixel
                        + weights["perceptual"] * perceptual
                        + ramp * weights["adversarial"] * adv
                    )
                    identity_loss = pixel.new_zeros(())
                    if feedback is not None:
                        identity_loss = cfg["identity_training"][
                            "weight"
                        ] * feedback.loss(prediction, low, base, high, batch[3:])
                        loss = loss + identity_loss
                        totals["identity"] = (
                            totals.get("identity", 0.0)
                            + float(identity_loss.detach()) / accumulation
                        )
                    if state["step"] % per_epoch == 0:
                        for label, term in (
                            ("pixel_gradient", pixel),
                            ("perceptual_gradient", weights["perceptual"] * perceptual),
                            ("identity_gradient", identity_loss),
                            (
                                "adversarial_gradient",
                                ramp * weights["adversarial"] * adv,
                            ),
                        ):
                            if term.requires_grad:
                                gradient = torch.autograd.grad(
                                    term, model.output.weight, retain_graph=True
                                )[0]
                                totals[label] = (
                                    totals.get(label, 0.0)
                                    + float(gradient.norm()) / accumulation
                                )
                    if not torch.isfinite(loss):
                        raise ValueError(
                            "Nonfinite generator loss; keep last complete checkpoint"
                        )
                    (loss / accumulation).backward()
                    for key, value in zip(
                        ("pixel", "perceptual", "adversarial", "discriminator"),
                        (pixel, perceptual, adv, d_loss),
                    ):
                        totals[key] += float(value.detach()) / accumulation
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                if discriminator:
                    torch.nn.utils.clip_grad_norm_(
                        discriminator.parameters(), 10.0, error_if_nonfinite=True
                    )
                optimizer.step()
                if discriminator:
                    d_optimizer.step()
                update_ema(averaged, model, cfg["ema_decay"])
                state["step"] += 1
                state["epoch_batches"] += 1
                for key, value in totals.items():
                    state["epoch_sums"][key] = state["epoch_sums"].get(key, 0.0) + value
                state["training_seconds"] += time.monotonic() - began
                if state["step"] % 25 == 0:
                    report("running", losses=totals)
                    rate = state["step"] / max(state["training_seconds"], 1e-12)
                    print(
                        f"Update {state['step']} epoch {epoch + 1} objective {cfg['objective']} "
                        f"LR {state['learning_rate']:.7g} rate {rate:.3f} updates/s "
                        f"training_hours {state['training_seconds'] / 3600:.2f} "
                        f"next_validation {(epoch + 1) * per_epoch - state['step']} updates "
                        f"losses {totals}",
                        flush=True,
                    )
                if state["step"] % cfg["checkpoint_every"] == 0:
                    checkpoint()
                if (
                    stop_after_updates is not None
                    and state["step"] >= stop_after_updates
                ):
                    return save_pause()
        if requested_stop():
            return 0
        # validation can be resumed from the completed training epoch without repeating updates
        state["epoch"] = epoch + 1
        if not record_validation():
            state["epoch"] = epoch
            return save_pause()
        if cfg["stage"] == "warm":
            value = state["history"][-1]["direct_l1"]
            if value < state["anchor"] * (1 - cfg["relative_improvement"]):
                state["anchor"], state["bad"] = value, 0
            else:
                state["bad"] += 1
            if state["bad"] >= cfg["plateau_patience"]:
                if state["learning_rate"] > cfg["minimum_learning_rate"]:
                    state["learning_rate"] = max(
                        cfg["minimum_learning_rate"], state["learning_rate"] / 2
                    )
                    state["bad"] = 0
                elif state["epoch"] >= cfg["minimum_warm_epochs"]:
                    state["status"] = "warm_plateau"
        for opt in (optimizer, d_optimizer):
            if opt:
                for group in opt.param_groups:
                    group["lr"] = state["learning_rate"]
        if (
            cfg["stage"] == "warm"
            and cfg["schedule_epochs"]
            and state["epoch"] >= cfg["schedule_epochs"]
        ):
            state["status"] = "warm_ceiling"
        elif cfg["stage"] != "warm" and state["epoch"] >= target:
            state["status"] = "schedule_complete"
        checkpoint()
        report(state["status"])
        if cfg["stage"] == "warm" and state["status"] != "running":
            # publish a single immutable starting checkpoint for all objective branches
            ready = output / "ready.pt"
            if not ready.exists():
                saved = torch.load(
                    output / "best_l1.pt", map_location="cpu", weights_only=True
                )
                atomic_save(ready, saved)
            return 0
    return 0
