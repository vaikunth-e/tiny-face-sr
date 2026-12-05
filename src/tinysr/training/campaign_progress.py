"""Readable training progress and validation trends without loading checkpoints"""

import json
from pathlib import Path
import time

from tinysr.common.io import write_json


def trends(history, window=5, relative=0.001):
    """Compare recent best scores with the best before the review window"""
    result = {}
    if len(history) <= window:
        return result
    for key in history[-1]:
        if not key.endswith(
            (
                "_l1",
                "_lpips",
                "_feature",
                "_psnr",
                "_identity_cosine",
                "_identity_shortfall",
                "_identity_decline_fraction",
            )
        ):
            continue
        if "_pixel_identity_" in key or "_bicubic_identity_" in key:
            continue
        if key.startswith(("train_", "two_step_bicubic", "direct_bicubic")):
            continue
        values = [row[key] for row in history if key in row]
        if len(values) <= window:
            continue
        higher = key.endswith(("_psnr", "_identity_cosine"))
        best = max if higher else min
        before, recent = best(values[:-window]), best(values[-window:])
        gain = recent - before if higher else before - recent
        fraction = gain / max(abs(before), 1e-12)
        result[key] = {
            "current": values[-1],
            "best": best(values),
            "relative_gain": fraction,
            "little_recent_gain": fraction < relative,
        }
    return result


def publish(output, cfg, state, phase, open_ended=False, **details):
    """Publish elapsed work, epoch progress and independent validation indicators"""
    per_epoch = state.get("steps_per_epoch", 0)
    step = state["step"]
    seconds = state.get("training_seconds", 0)
    rate = step / seconds if seconds > 0 else None
    rate = details.get("session_updates_per_second") or rate
    remaining = per_epoch - step % per_epoch if per_epoch else None
    # the epoch counter still refers to the previous epoch during boundary validation
    if per_epoch and step == (state["epoch"] + 1) * per_epoch:
        remaining = 0
    write_json(
        Path(output) / "progress.json",
        {
            "schema": "tinysr.campaign_progress.v1",
            "status": phase,
            "updated_unix": time.time(),
            "epoch": state["epoch"],
            "step": step,
            "learning_rate": state["learning_rate"],
            "training_seconds": seconds,
            "updates_per_second": rate,
            "seconds_to_validation": (
                remaining / rate if rate and remaining is not None else None
            ),
            "comparison_updates": cfg["total_updates"],
            "open_ended": open_ended,
            "validation_trends": trends(state["history"]),
            "review_window_epochs": 5,
            "review_relative_gain": 0.001,
            **details,
        },
    )


def validation_progress(output, mode, measured, total):
    """Refresh validation progress so long evaluations do not look stalled"""
    path = Path(output) / "progress.json"
    if path.exists():
        document = json.loads(path.read_text())
        document.update(
            status="validating",
            updated_unix=time.time(),
            validation_mode=mode,
            validation_measured=measured,
            validation_total=total,
        )
        write_json(path, document)


def control(root, node, action):
    """Request a checkpointed stop or clear that request before resubmission"""
    if not node or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_" for c in node):
        raise ValueError("Use a campaign node identifier")
    folder = Path(root) / node
    if not folder.is_dir():
        raise FileNotFoundError("The training node has not created its output yet")
    request = folder / "stop.request"
    if action == "stop":
        write_json(request, {"action": "stop"})
        print(
            f"{node}: stop requested; the trainer will save at the next safe boundary"
        )
    else:
        request.unlink(missing_ok=True)
        print(f"{node}: stop request cleared; requeue its saved Slurm job to resume")
