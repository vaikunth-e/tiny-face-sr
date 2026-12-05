"""Explicit training graph, asset checks, and dependency-aware Slurm submission"""

import json
from pathlib import Path
import subprocess

from tinysr.common.io import sha256, write_json

DEFAULTS = {
    "seed": 1337,
    "input_size": 128,
    "batch_size": 2,
    "micro_batch": 1,
    "workers": 4,
    "checkpoint_every": 250,
    "patch_size": 256,
    "discriminator_width": 32,
    "adversarial_ramp_epochs": 5,
    "schedule_epochs": None,
    "total_updates": 400000,
    "lr_milestones": [50000, 100000, 200000, 300000],
    "lr_gamma": 0.5,
    "ema_decay": 0.999,
    "learning_rate": 1e-4,
    "minimum_learning_rate": 1e-6,
    "minimum_warm_epochs": 10,
    "plateau_patience": 5,
    "relative_improvement": 0.001,
}


def make_plan(output, seed=1337, candidates=None):
    """Declare fourteen candidates and five shared reconstruction preparations"""
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a new campaign plan file")
    nodes = []
    for scale in (3, 8):
        for name, architecture, channels, blocks in (
            ("small", "residual", 64, 16),
            ("large", "residual", 128, 32),
            ("dense", "dense", 64, 23),
        ):
            model = {
                "architecture": architecture,
                "channels": channels,
                "blocks": blocks,
                "scale": scale,
                "input_size": 128,
            }
            base = (
                "original" if name == "small" and scale == 8 else f"warm_{name}_{scale}"
            )
            if base != "original":
                cfg = {
                    **DEFAULTS,
                    "seed": seed,
                    "stage": "warm",
                    "model": model,
                    "learning_rate": 1e-4,
                    "minimum_learning_rate": 1e-6,
                    "objective": "pixel",
                    "loss_weights": {
                        "pixel": 1.0,
                        "perceptual": 0.0,
                        "adversarial": 0.0,
                    },
                }
                nodes.append(
                    {
                        "id": base,
                        "parent": "original" if name == "small" else None,
                        "config": cfg,
                    }
                )
            for objective in (
                ("gan",) if name == "dense" else ("pixel", "perceptual", "gan")
            ):
                cfg = {
                    **DEFAULTS,
                    "seed": seed,
                    "stage": "objective",
                    "model": model,
                    "objective": objective,
                    "loss_weights": {
                        "pixel": 1.0,
                        "perceptual": 1.0 if objective != "pixel" else 0.0,
                        "adversarial": 0.1 if objective == "gan" else 0.0,
                    },
                }
                nodes.append(
                    {"id": f"{name}_{scale}_{objective}", "parent": base, "config": cfg}
                )
    if candidates:
        lookup = {n["id"]: n for n in nodes}
        wanted = set(candidates)
        if any(
            n not in lookup or lookup[n]["config"]["stage"] != "objective"
            for n in wanted
        ):
            raise ValueError("Select final candidate identifiers from the full plan")
        for name in list(wanted):
            parent = lookup[name]["parent"]
            while parent not in (None, "original"):
                wanted.add(parent)
                parent = lookup[parent]["parent"]
        nodes = [n for n in nodes if n["id"] in wanted]
    write_json(output, {"schema": "tinysr.campaign_plan.v1", "nodes": nodes})
    print(
        f"Prepared {sum(n['config']['stage'] == 'objective' for n in nodes)} candidates and {sum(n['config']['stage'] == 'warm' for n in nodes)} shared preparation jobs",
        flush=True,
    )


def read_plan(path):
    """Reject ambiguous job names and forward dependencies before submitting"""
    plan = json.loads(Path(path).read_text())
    if plan.get("schema") != "tinysr.campaign_plan.v1":
        raise ValueError("Unknown campaign plan")
    seen = {"original"}
    for node in plan["nodes"]:
        name = node["id"]
        if (
            name in seen
            or not name
            or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_" for c in name)
        ):
            raise ValueError("Job names must be unique lowercase identifiers")
        if node["parent"] is not None and node["parent"] not in seen:
            raise ValueError("Parent must appear earlier in the plan")
        seen.add(name)
    return plan


def execute_node(
    plan,
    node_id,
    root,
    data,
    audit,
    vgg,
    original,
    device="cuda",
    until_epoch=None,
    open_ended=False,
    source_root=None,
):
    """Resolve one immutable parent checkpoint and resume exactly one training node"""
    from .campaign_engine import run

    plan = read_plan(plan)
    node = next(n for n in plan["nodes"] if n["id"] == node_id)
    parent_root = Path(source_root) if source_root else Path(root)
    parent = (
        original
        if node["parent"] == "original"
        else parent_root / node["parent"] / "ready.pt" if node["parent"] else None
    )
    if parent and not Path(parent).is_file():
        raise FileNotFoundError(
            "Parent preparation is not ready; inspect its Slurm job and log"
        )
    resume = parent_root / node_id / "last.pt" if source_root else None
    return run(
        node["config"],
        data,
        audit,
        Path(root) / node_id,
        vgg,
        parent,
        device,
        until_epoch,
        open_ended=open_ended,
        resume_from=resume if resume and resume.exists() else None,
    )


def status(plan, root):
    """Show saved progress without loading multi-gigabyte optimizer checkpoints"""
    result = []
    receipt = Path(root) / "jobs.json"
    selected = None
    if receipt.exists():
        selected = json.loads(receipt.read_text()).get("policy", {}).get("nodes")
    for node in read_plan(plan)["nodes"]:
        if selected and node["id"] not in selected:
            continue
        folder = Path(root) / node["id"]
        import zipfile

        path = folder / "metrics_only.zip"
        progress = {}
        if path.exists():
            with zipfile.ZipFile(path) as archive:
                progress = json.loads(archive.read("metrics.json"))
        live = folder / "progress.json"
        if live.exists():
            progress.update(json.loads(live.read_text()))
        result.append(
            {
                "id": node["id"],
                "epoch": progress.get("epoch", 0),
                "step": progress.get("step", 0),
                "status": progress.get("status", "not_started"),
                "ready": (folder / "ready.pt").exists(),
                "checkpoint": (folder / "last.pt").exists(),
                **{
                    k: progress[k]
                    for k in (
                        "learning_rate",
                        "updates_per_second",
                        "seconds_to_validation",
                        "open_ended",
                        "updated_unix",
                        "validation_trends",
                        "session_elapsed_seconds",
                        "session_updates_per_second",
                        "validation_mode",
                        "validation_measured",
                        "validation_total",
                    )
                    if k in progress
                },
            }
        )
    print(json.dumps(result, indent=2))


def submit(
    plan,
    root,
    data,
    audit,
    vgg,
    original,
    partition="gpu-highvram",
    constraint=None,
    account=None,
    time_limit="5-00:00:00",
    dry_run=False,
    until_epoch=None,
    nodes=None,
    open_ended=False,
    source_root=None,
):
    """Submit one GPU per node with shared-parent dependencies and five-day limits"""
    from .campaign_engine import writer_lock

    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with writer_lock(root / "submission.lock"):
        return _submit(
            plan,
            root,
            data,
            audit,
            vgg,
            original,
            partition,
            constraint,
            account,
            time_limit,
            dry_run,
            until_epoch,
            nodes,
            open_ended,
            source_root,
        )


def _submit(
    plan,
    root,
    data,
    audit,
    vgg,
    original,
    partition,
    constraint,
    account,
    time_limit,
    dry_run,
    until_epoch=None,
    nodes=None,
    open_ended=False,
    source_root=None,
):
    """Check the Slurm request and record submitted node IDs and dependency receipts"""
    plan_path = Path(plan).resolve()
    document = read_plan(plan_path)
    selected = document["nodes"]
    if nodes:
        selected = [n for n in selected if n["id"] in nodes]
        if set(nodes) != {n["id"] for n in selected}:
            raise ValueError("Unknown selected campaign node")
    if open_ended and until_epoch is not None:
        raise ValueError("Choose open-ended training or an epoch endpoint")
    if source_root:
        source_root = Path(source_root).resolve()
        if source_root == root:
            raise ValueError("Import into a different run root")
        if any(n["config"]["stage"] == "warm" for n in selected):
            raise ValueError("Select objective nodes when reusing source outputs")
        # check every chosen source before submitting any GPU jobs
        import zipfile

        for node in selected:
            existing = source_root / node["id"]
            if (existing / "last.pt").exists():
                with zipfile.ZipFile(existing / "metrics_only.zip") as archive:
                    saved_progress = json.loads(archive.read("metrics.json"))
                if saved_progress["status"] != "schedule_complete":
                    raise ValueError(
                        "Wait for the original objective schedule to finish"
                    )
            parent = node["parent"]
            if (
                parent not in (None, "original")
                and not (source_root / parent / "ready.pt").exists()
            ):
                raise FileNotFoundError("The reconstruction parent is not ready")
    elif nodes:
        names = {n["id"] for n in selected}
        if any(
            n["parent"] not in (None, "original") and n["parent"] not in names
            for n in selected
        ):
            raise ValueError(
                "Include the selected nodes' parents or supply --source-root"
            )
    script = Path(__file__).resolve().parents[3] / "scripts/campaign.slurm"
    paths = [Path(x).resolve() for x in (data, audit, vgg, original)]
    if any(not p.exists() for p in paths):
        raise FileNotFoundError(
            "Data, CPU audit, VGG and original checkpoint must all exist before submission"
        )
    # the live scheduler remains authoritative if documentation and cluster settings differ
    if not dry_run:
        from .campaign_metrics import ASSETS

        proof = json.loads((root.parent / "preflight/preflight.json").read_text())
        if (
            proof.get("schema") != "tinysr.campaign_preflight.v1"
            or not proof["device"].startswith("cuda")
            or proof["plan_sha256"] != sha256(plan_path)
            or proof["vgg_sha256"] != sha256(vgg)
            or proof.get("metric_assets")
            != {name: sha256(Path(vgg).parent / name) for name in ASSETS}
        ):
            raise ValueError(
                "Run the matching CUDA preflight in the campaign preflight directory first"
            )
        identity_nodes = {
            n["id"] for n in selected if n["config"].get("identity_training")
        }
        if identity_nodes and identity_nodes != {
            r["id"] for r in proof.get("identity_cases", [])
        }:
            raise ValueError(
                "Run the identity gradient preflight for every selected comparison"
            )
        subprocess.run(["scontrol", "show", "partition", partition], check=True)
        subprocess.run(
            [
                "sbatch",
                "--test-only",
                f"--partition={partition}",
                f"--time={time_limit}",
                "--gpus=1",
                "--cpus-per-task=4",
                "--mem=48G",
                *([f"--account={account}"] if account else []),
                *([f"--constraint={constraint}"] if constraint else []),
                str(script),
                "--probe",
            ],
            check=True,
        )
    receipt = root / (f"jobs_until_{until_epoch}.json" if until_epoch else "jobs.json")
    saved = (
        json.loads(receipt.read_text())
        if receipt.exists()
        else {"plan_sha256": sha256(plan_path), "jobs": {}}
    )
    policy = {
        "source_root": str(source_root) if source_root else None,
        "open_ended": open_ended,
        "nodes": sorted(nodes) if nodes else None,
    }
    if (
        receipt.exists()
        and saved.get(
            "policy", {"source_root": None, "open_ended": False, "nodes": None}
        )
        != policy
    ):
        raise ValueError("Submission policy changed; use another run root")
    if saved["plan_sha256"] != sha256(plan_path):
        raise ValueError("Submission plan changed; use a new run root for another plan")
    jobs = dict(saved["jobs"])
    # check the whole extension wave before submitting any new job
    if until_epoch and not dry_run:
        import zipfile

        for node in selected:
            if node["config"]["stage"] == "warm" or node["id"] in jobs:
                continue
            with zipfile.ZipFile(root / node["id"] / "metrics_only.zip") as archive:
                progress = json.loads(archive.read("metrics.json"))
            if (
                progress["status"] != "schedule_complete"
                or progress["epoch"] >= until_epoch
            ):
                raise ValueError(
                    "Extensions require finished objective schedules and a later epoch target"
                )
    for node in selected:
        name, parent = node["id"], node["parent"]
        if until_epoch and node["config"]["stage"] == "warm":
            continue
        if name in jobs:
            print(
                f"{name}: already submitted as {jobs[name]}; use scontrol requeue to resume a failed job",
                flush=True,
            )
            continue
        options = [
            "sbatch",
            "--parsable",
            f"--job-name=sr-{name}",
            f"--partition={partition}",
            f"--time={time_limit}",
            "--gpus=1",
            "--cpus-per-task=4",
            "--mem=48G",
            "--signal=B:USR1@180",
            "--requeue",
            "--open-mode=append",
            f"--output={root}/slurm-%x-%j.log",
            f"--chdir={script.parent.parent}",
        ]
        if constraint:
            options.append(f"--constraint={constraint}")
        if account:
            options.append(f"--account={account}")
        if parent not in (None, "original") and not until_epoch and not source_root:
            options.append(f"--dependency=afterok:{jobs[parent]}")
        arguments = [str(script), str(plan_path), name, str(root), *map(str, paths)]
        if until_epoch:
            arguments.extend(("--until-epoch", str(until_epoch)))
        if open_ended:
            arguments.append("--open-ended")
        if source_root:
            arguments.extend(("--source-root", str(source_root)))
        command = options + arguments
        if dry_run:
            import shlex

            print(shlex.join(command), flush=True)
            job = f"DRY_{len(jobs)}"
        else:
            job = subprocess.check_output(command, text=True).strip().split(";")[0]
            if not job.isdigit():
                raise ValueError("Unexpected Slurm submission response")
        jobs[name] = job
        if not dry_run:
            write_json(
                receipt,
                {"plan_sha256": saved["plan_sha256"], "jobs": jobs, "policy": policy},
            )
        print(f"{name}: {job}", flush=True)
    return jobs


def preflight(plan, vgg, output, device="cuda"):
    """Run one full-size GAN update per architecture/scale before long allocations"""
    import gc
    import time
    import torch
    from torch.nn import functional as F
    from tinysr.common.device import select_device
    from tinysr.models.generative import generator, PatchDiscriminator
    from .campaign_losses import VGGFeatures, patch_triplet, feature_loss
    from .campaign_metrics import AlexLPIPS, ASSETS

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    device = select_device(device)
    features = VGGFeatures(vgg).to(device)
    metric = AlexLPIPS(Path(vgg).parent).to(device)
    configs = {
        json.dumps(n["config"]["model"], sort_keys=True): n["config"]["model"]
        for n in read_plan(plan)["nodes"]
    }
    results = []
    for cfg in configs.values():
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        began = time.monotonic()
        model, disc = generator(cfg).to(device), PatchDiscriminator().to(device)
        opt, dopt = (
            torch.optim.Adam(model.parameters()),
            torch.optim.Adam(disc.parameters()),
        )
        low = torch.rand(1, 3, cfg["input_size"], cfg["input_size"], device=device)
        side = cfg["input_size"] * cfg["scale"]
        high = torch.rand(1, 3, side, side, device=device)
        base = F.interpolate(low, (side, side), mode="bicubic", align_corners=False)
        prediction = model(low, base)
        pp, hp, bp = patch_triplet(prediction, high, base)
        dloss = (
            F.relu(1 - disc(hp, bp)).mean() + F.relu(1 + disc(pp.detach(), bp)).mean()
        )
        dloss.backward()
        disc.requires_grad_(False).eval()
        loss = (
            F.l1_loss(prediction, high)
            + feature_loss(features, prediction, high, pp, hp)
            - 0.1 * disc(pp, bp).mean()
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        dopt.step()
        with torch.no_grad():
            perceptual_distance = float(metric(prediction.clamp(0, 1), high))
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        record = {
            "model": cfg,
            "parameters": sum(p.numel() for p in model.parameters()),
            "seconds": time.monotonic() - began,
            "loss": float(loss.detach()),
            "lpips": perceptual_distance,
            "peak_allocated_bytes": (
                torch.cuda.max_memory_allocated() if device.startswith("cuda") else None
            ),
        }
        results.append(record)
        print(json.dumps(record), flush=True)
        del low, high, base, prediction, pp, hp, bp, loss, dloss, model, disc, opt, dopt
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    identity_cases = []
    if any(n["config"].get("identity_training") for n in read_plan(plan)["nodes"]):
        from .campaign_identity import preflight_identity

        identity_cases = preflight_identity(read_plan(plan), features, device)
    write_json(
        output / "preflight.json",
        {
            "schema": "tinysr.campaign_preflight.v1",
            "device": device,
            "plan_sha256": sha256(plan),
            "vgg_sha256": sha256(vgg),
            "metric_assets": {name: sha256(Path(vgg).parent / name) for name in ASSETS},
            "results": results,
            "identity_cases": identity_cases,
        },
    )


def collect(root, output):
    """Bundle only named anonymous metric archives from the submitted campaign"""
    import zipfile

    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError("Choose a new metrics collection path")
    output.parent.mkdir(parents=True, exist_ok=True)
    jobs = json.loads((root / "jobs.json").read_text())["jobs"]
    with zipfile.ZipFile(output, "x", zipfile.ZIP_DEFLATED) as archive:
        for name in jobs:
            if any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_" for c in name):
                raise ValueError("Invalid node name in submission receipt")
            path = root / name / "metrics_only.zip"
            if path.exists():
                with zipfile.ZipFile(path) as metrics:
                    document = json.loads(metrics.read("metrics.json"))
                if document.get("schema") != "tinysr.campaign_metrics.v1":
                    raise ValueError("Unexpected metrics schema")
                archive.writestr(
                    zipfile.ZipInfo(name + ".json"),
                    json.dumps(document, allow_nan=False),
                )
