"""Prepare shared checkpoint copies and six identity comparisons at each scale"""

from copy import deepcopy
import math
from pathlib import Path
import shutil

import torch

from tinysr.common.io import sha256, write_json
from tinysr.models.generative import generator, PatchDiscriminator
from .campaign import read_plan
from .campaign_identity import METHODS, FACE_WEIGHTS, asset_hashes


def freeze(source, destination):
    """Copy a completed source once without overwriting an existing study asset"""
    source, destination = Path(source), Path(destination)
    if destination.exists():
        if sha256(source) != sha256(destination):
            raise ValueError("A frozen study checkpoint differs from its source")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".part")
    shutil.copyfile(source, temporary)
    if sha256(source) != sha256(temporary):
        raise ValueError("Checkpoint changed while it was being copied")
    temporary.replace(destination)


def prepare(source, output, assets, scales=(3, 8), weight=0.05, seed=1337):
    """Reuse complete GAN states and pixel controls without copying dataset images"""
    source, output, assets = [Path(p).resolve() for p in (source, output, assets)]
    if output == source or output.is_relative_to(source):
        raise ValueError("Use a new study directory outside the original campaign")
    if (
        not math.isfinite(weight)
        or not weight > 0
        or not scales
        or any(s not in (3, 8) for s in scales)
    ):
        raise ValueError("Choose a positive identity weight and scales 3 and/or 8")
    if (output / "plan.json").exists():
        raise FileExistsError("The study already has a plan; use its launch receipt")
    upstream = {n["id"]: n for n in read_plan(source / "plan.json")["nodes"]}
    fingerprints = asset_hashes(assets)
    nodes = []
    receipts = []
    for scale in sorted(set(scales)):
        name = f"large_{scale}_gan"
        origin = source / "runs" / name / "last.pt"
        saved = torch.load(origin, map_location="cpu", weights_only=True)
        cfg = saved["identity"]["config"]
        if (
            saved["state"]["status"] != "schedule_complete"
            or saved["state"]["step"] != cfg["total_updates"]
            or cfg != upstream[name]["config"]
            or cfg["objective"] != "gan"
            or cfg["model"]["scale"] != scale
            or saved["discriminator"] is None
        ):
            raise ValueError(
                "Use a completed original GAN schedule with its discriminator"
            )
        # load every tensor strictly before twelve expensive jobs are queued
        model = generator(cfg["model"])
        model.load_state_dict(saved["model"], strict=True)
        model.load_state_dict(saved["ema"], strict=True)
        disc = PatchDiscriminator(cfg["discriminator_width"])
        disc.load_state_dict(saved["discriminator"], strict=True)
        checkpoint = output / "initial" / f"large_{scale}_gan.pt"
        pixel = output / "initial" / f"large_{scale}_pixel.pt"
        freeze(origin, checkpoint)
        freeze(source / "runs" / f"large_{scale}_pixel" / "best_l1.pt", pixel)
        reference = torch.load(pixel, map_location="cpu", weights_only=True)
        if (
            reference["model_config"] != cfg["model"]
            or reference["objective"] != "pixel"
        ):
            raise ValueError(
                "The pixel reference must match the GAN's architecture and scale"
            )
        model.load_state_dict(reference["model_state"], strict=True)
        files = {str(checkpoint): sha256(checkpoint), str(pixel): sha256(pixel)}
        files.update(
            {
                str(assets / FACE_WEIGHTS[name]): digest
                for name, digest in fingerprints.items()
            }
        )
        for method in METHODS:
            candidate = deepcopy(cfg)
            # start a new objective phase with one optimizer policy for every arm
            candidate.update(
                seed=seed,
                schedule_epochs=None,
                lr_milestones=[],
                learning_rate=saved["state"]["learning_rate"],
                adversarial_ramp_epochs=0,
                identity_training={
                    "method": method,
                    "weight": 0.0 if method == "none" else weight,
                    "assets": str(assets),
                    "pixel": str(pixel),
                    "checkpoint": str(checkpoint),
                    "files": files,
                    "downscaled_size": cfg["input_size"] // 2,
                },
            )
            nodes.append(
                {"id": f"iat_{scale}_{method}", "parent": None, "config": candidate}
            )
        receipts.append(
            {
                "scale": scale,
                "source_step": saved["state"]["step"],
                "source_epoch": saved["state"]["epoch"],
                "generator_sha256": sha256(checkpoint),
                "pixel_sha256": sha256(pixel),
            }
        )
        del model, disc, saved, reference
    output.mkdir(parents=True, exist_ok=True)
    write_json(
        output / "initialization.json",
        {"groups": receipts, "optimizer_policy": "restart_adam"},
    )
    write_json(
        output / "plan.json", {"schema": "tinysr.campaign_plan.v1", "nodes": nodes}
    )
    print(
        f"Prepared {len(nodes)} identity comparison jobs from existing trained weights",
        flush=True,
    )
