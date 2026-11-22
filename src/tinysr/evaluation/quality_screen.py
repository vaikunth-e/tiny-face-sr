"""Resumable desktop quality screen with matched images and three review criteria"""

import csv
import itertools
import json
import random
import subprocess
import sys
import time
import zipfile
from functools import wraps
from pathlib import Path

import numpy as np
from PIL import Image

from tinysr.common.io import sha256, write_json
from tinysr.evaluation.compare import load_scenes, resolve, comparison_sheet
from tinysr.evaluation.references import compose_rgb
from tinysr.models.quality import CANDIDATES, EXTERNALS, HatRGB
from tinysr.models.references import ReferenceRGB

CRITERIA = ("preference", "fine_detail_preference", "source_consistency_preference")


def _exclusive(function):
    """Prevent simultaneous inference and review writes to the same experiment"""

    @wraps(function)
    def wrapped(output, *args, **kwargs):
        lock = Path(output) / "screen.lock"
        with lock.open("x", encoding="utf-8") as stream:
            stream.write("active operation\n")
        try:
            return function(output, *args, **kwargs)
        finally:
            lock.unlink(missing_ok=True)

    return wrapped


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def initialize(scenes, output, reuse=None):
    """Freeze an experiment and optionally reuse a verified prior whole-frame reference"""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new quality screen directory")
    data, base = load_scenes(scenes)
    for row in data["scenes"]:
        row["source"] = str(resolve(base, row["source"]).resolve())
        for key in ("camera_bicubic", "saved_c16"):
            if row.get(key):
                row[key]["path"] = str(resolve(base, row[key]["path"]).resolve())
    local = output / "local_only"
    local.mkdir(parents=True)
    write_json(local / "frozen_scenes.json", data)
    report = {
        "schema": "tinysr.quality_screen.v1",
        "scene_count": len(data["scenes"]),
        "status": "pending_inference",
        "camera_hr_ground_truth": False,
        "requested_models": list(CANDIDATES),
        "models": {},
        "rows": [],
        "candidates": {n: "pending" for n in CANDIDATES},
    }
    for row in data["scenes"]:
        folder = local / row["scene_id"]
        folder.mkdir()
        with Image.open(row["source"]) as im:
            source = im.convert("RGB")
        source.save(folder / "source_qvga.png")
        if row.get("camera_bicubic"):
            with Image.open(row["camera_bicubic"]["path"]) as im:
                baseline = im.convert("RGB")
        else:
            baseline = source.resize((1280, 960), Image.Resampling.BICUBIC)
        baseline.save(folder / "bicubic.png")
        # the native image gives a consistent visual reference for resemblance ratings
        source.resize((1280, 960), Image.Resampling.NEAREST).save(
            folder / "source_nearest.png"
        )
    write_json(output / "comparison.json", report)
    try:
        if reuse:
            _reuse_reference(Path(reuse).resolve(), output, data, report)
    finally:
        write_json(output / "comparison.json", report)
        export_package(output)
    print("Quality screen initialized:", output)
    return report


def _reuse_reference(prior, output, data, report):
    """Require identical source content, ROI and background before reusing a prediction"""
    old = _read(prior / "comparison.json")
    frozen, _ = load_scenes(prior / "local_only/frozen_scenes.json")
    by_hash = {r["source_sha256_local"]: r for r in frozen["scenes"]}
    name = "RealESRGAN_x4plus"
    if name not in old.get("models", {}):
        raise ValueError("Prior run lacks RealESRGAN metadata")
    staged = []
    for index, row in enumerate(data["scenes"], 1):
        match = by_hash.get(row["source_sha256_local"])
        if not match or match["roi"] != row["roi"]:
            raise ValueError("Prior run does not match every source and ROI")
        prior_folder = prior / "local_only" / match["scene_id"]
        folder = output / "local_only" / row["scene_id"]
        with (
            Image.open(prior_folder / "bicubic.png") as a,
            Image.open(folder / "bicubic.png") as b,
        ):
            if not np.array_equal(
                np.asarray(a.convert("RGB")), np.asarray(b.convert("RGB"))
            ):
                raise ValueError("Prior comparison used a different bicubic background")
        with Image.open(prior_folder / (name + "_whole_frame.png")) as im:
            prediction = im.convert("RGB")
        if prediction.size != (1280, 960):
            raise ValueError("Prior reference geometry differs")
        staged.append((index, row, folder, prediction))
    for index, row, folder, prediction in staged:
        prediction.save(folder / (name + "_whole_frame.png"))
        with Image.open(folder / "bicubic.png") as baseline:
            compose_rgb(
                baseline.convert("RGB"), np.asarray(prediction), row["roi"]
            ).save(folder / (name + ".png"))
        report["rows"].append({"model": name, "scene_index": index, "reused": True})
    report["models"][name] = old["models"][name]
    report["candidates"][name] = "complete"


def _external(name, config, source, roi, attempt):
    """Run upstream code in its own interpreter and retain commands and errors locally"""
    from tinysr.models import quality_worker

    kind = CANDIDATES[name]["kind"]
    if kind not in config:
        raise RuntimeError("Run quality setup --kind " + kind + " before inference")
    profile = config[kind]
    root = Path(profile["root"]).resolve()
    interpreter = Path(profile["python"]).resolve()
    # a receipt ties every upstream checkpoint and checkout revision to this run
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    if revision != EXTERNALS[kind][1]:
        raise ValueError(
            "External checkout differs from the registered source revision"
        )
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, text=True
    )
    if dirty:
        raise ValueError("External source checkout has tracked changes")
    checkpoint = Path(profile["checkpoint"]).resolve()
    meta = {
        "checkpoint_sha256": sha256(checkpoint),
        "file_bytes": checkpoint.stat().st_size,
        "upstream_revision": revision,
        "precision": "fp32" if kind == "codeformer" else "mixed",
        "semantics": "direct_rgb",
        "scope": kind,
    }
    request = {
        **CANDIDATES[name],
        "root": str(root),
        "revision": revision,
        "checkpoint": str(checkpoint),
        "source": str(source),
        "roi": roi,
        "prediction": str(attempt / "prediction.png"),
        "stats": str(attempt / "stats.json"),
    }
    if kind == "supir":
        import yaml

        template = root / "options/SUPIR_v0.yaml"
        settings = yaml.safe_load(template.read_text(encoding="utf-8"))
        # replace only checkpoint locations, keeping upstream architecture and sampler settings
        settings["SDXL_CKPT"] = str(Path(profile["base_checkpoint"]).resolve())
        settings["SUPIR_CKPT_Q"] = str(checkpoint)
        settings["SUPIR_CKPT_F"] = str(checkpoint)
        option = attempt / "supir.yaml"
        option.write_text(yaml.safe_dump(settings), encoding="utf-8")
        request["configuration"] = str(option)
        request["base_checkpoint"] = settings["SDXL_CKPT"]
        meta["base_checkpoint_sha256"] = sha256(settings["SDXL_CKPT"])
        from tinysr.models.downloads import SDXL_BASE, SUPIR_Q

        if (
            meta["base_checkpoint_sha256"] != SDXL_BASE["sha256"]
            or meta["checkpoint_sha256"] != SUPIR_Q["sha256"]
        ):
            raise ValueError(
                "SUPIR profile differs from the pinned checkpoint identities"
            )
        meta["text_encoder_initialization"] = "sdxl_base"
        meta.update(
            {
                "seed": 1234,
                "steps": 50,
                "captioning": False,
                "positive_prompt": "a natural photograph",
                "control_scale": 1.0,
            }
        )
    else:
        # detector and parser weights are part of the face restoration pipeline identity
        auxiliaries = sorted((root / "weights/facelib").glob("*.pth"))
        if not auxiliaries:
            raise FileNotFoundError(
                "Download CodeFormer facelib weights before inference"
            )
        meta["auxiliary_sha256"] = {p.name: sha256(p) for p in auxiliaries}
        meta["fidelity"] = CANDIDATES[name]["fidelity"]
    write_json(attempt / "request.json", request)
    write_json(attempt / "identity.json", meta)
    command = [
        str(interpreter),
        str(Path(quality_worker.__file__).resolve()),
        str(attempt / "request.json"),
    ]
    write_json(attempt / "command.json", {"argv": command, "cwd": str(root)})
    begin = time.perf_counter()
    with (attempt / "console.txt").open("w", encoding="utf-8") as log:
        subprocess.run(
            command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True
        )
    with Image.open(attempt / "prediction.png") as im:
        prediction = np.asarray(im.convert("RGB")).copy()
    stats = _read(attempt / "stats.json")
    meta["parameters"] = stats.pop("parameters")
    if "text_encoder_tensors_loaded" in stats:
        meta["text_encoder_tensors_loaded"] = stats.pop("text_encoder_tensors_loaded")
    stats["process_wall_ms"] = (time.perf_counter() - begin) * 1000
    return prediction, stats, meta


@_exclusive
def run_screen(
    output, weights, reference_cache, device="cuda", models=None, external=None
):
    """Resume unfinished candidates while preserving completed predictions and failed attempts"""
    import torch

    output = Path(output).resolve()
    report = _read(output / "comparison.json")
    if (output / "local_only/blind_key.json").exists():
        raise ValueError(
            "Review set is frozen; initialize a new screen to change candidates"
        )
    data, _ = load_scenes(output / "local_only/frozen_scenes.json")
    selected = list(models or CANDIDATES)
    if (
        not selected
        or any(n not in CANDIDATES for n in selected)
        or len(set(selected)) != len(selected)
    ):
        raise ValueError("Use distinct registered quality candidates")
    config = _read(external) if external and Path(external).exists() else {}
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for name in selected:
        if report["candidates"][name] == "complete":
            print("Keeping completed candidate", name, flush=True)
            continue
        print("Running quality candidate", name, flush=True)
        adapter = None
        root = output / "local_only/attempts" / name
        root.mkdir(parents=True, exist_ok=True)
        attempt = root / ("attempt_%03d" % (len(list(root.iterdir())) + 1))
        attempt.mkdir()
        staged_rows = []
        try:
            kind = CANDIDATES[name]["kind"]
            if kind == "rrdb":
                adapter = ReferenceRGB(name, reference_cache, device, "fp32")
            elif kind == "hat":
                adapter = HatRGB(name, weights, device, "fp32")
            elif device != "cuda":
                raise ValueError("External quality profiles require explicit cuda")
            for index, row in enumerate(data["scenes"], 1):
                folder = output / "local_only" / row["scene_id"]
                # read validated originals rather than trusting editable derived input files
                with Image.open(row["source"]) as im:
                    source = im.convert("RGB")
                if adapter:
                    prediction, stats = adapter.predict(source)
                    meta = adapter.metadata
                else:
                    scene_attempt = attempt / row["scene_id"]
                    scene_attempt.mkdir()
                    source_path = scene_attempt / "input.png"
                    source.save(source_path)
                    prediction, stats, meta = _external(
                        name, config, source_path, row["roi"], scene_attempt
                    )
                Image.fromarray(prediction).save(folder / (name + "_whole_frame.png"))
                with Image.open(folder / "bicubic.png") as baseline:
                    begin = time.perf_counter()
                    final = compose_rgb(baseline.convert("RGB"), prediction, row["roi"])
                    stats["composition_ms"] = (time.perf_counter() - begin) * 1000
                    final.save(folder / (name + ".png"))
                staged_rows.append({"model": name, "scene_index": index, **stats})
            report["models"][name] = meta
            report["rows"] = [
                r for r in report["rows"] if r["model"] != name
            ] + staged_rows
            report["candidates"][name] = "complete"
        except Exception as exc:
            report["candidates"][name] = "failed"
            write_json(attempt / "failure.json", {"error_local": repr(exc)})
            print("Candidate failed; local diagnostics:", attempt, flush=True)
        finally:
            del adapter
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            complete = list(report["candidates"].values()).count("complete")
            report["status"] = (
                "inference_complete_review_pending"
                if complete == len(CANDIDATES)
                else "inference_partial"
            )
            write_json(output / "comparison.json", report)
            export_package(output)
    return report


@_exclusive
def prepare_review(output, available=False):
    """Freeze balanced pairs once, then summarize three independent preference criteria"""
    from tinysr.evaluation.review import summarize_review

    output = Path(output).resolve()
    report = _read(output / "comparison.json")
    local = output / "local_only"
    if not (local / "blind_key.json").exists():
        completed = [n for n, s in report["candidates"].items() if s == "complete"]
        if not completed or (len(completed) != len(CANDIDATES) and not available):
            raise ValueError(
                "Finish inference or explicitly use --available to review completed candidates only"
            )
        data, _ = load_scenes(local / "frozen_scenes.json")
        rng = random.Random(7331)
        keys, ratings = [], []
        for row in data["scenes"]:
            folder = local / row["scene_id"]
            # all candidates face the same bicubic control and every other candidate
            pairs = list(itertools.combinations(["bicubic", *completed], 2))
            rng.shuffle(pairs)
            for first, second in pairs:
                a, b = (first, second) if rng.randrange(2) else (second, first)
                pid = "pair_%04d" % (len(keys) + 1)
                with (
                    Image.open(folder / (a + ".png")) as ia,
                    Image.open(folder / (b + ".png")) as ib,
                ):
                    comparison_sheet(ia, ib, row["roi"]).save(folder / (pid + ".png"))
                keys.append(
                    {"pair_id": pid, "scene_id": row["scene_id"], "A": a, "B": b}
                )
                ratings.append(
                    {
                        "pair_id": pid,
                        "rater_id": "",
                        **{k: "" for k in CRITERIA},
                        "objectionable_artifact_A": "",
                        "objectionable_artifact_B": "",
                    }
                )
        with (local / "review.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(ratings[0]))
            writer.writeheader()
            writer.writerows(ratings)
        write_json(local / "blind_key.json", keys)
        report["review_models"] = completed
        write_json(output / "comparison.json", report)
    overall = summarize_review(output, write=False)
    overall["criteria"] = {
        field: summarize_review(output, preference_field=field, write=False)
        for field in CRITERIA[1:]
    }
    overall["status"] = (
        "complete"
        if all(
            r["status"] == "complete" for r in [overall, *overall["criteria"].values()]
        )
        else "partial"
    )
    write_json(output / "review_summary.json", overall)
    export_package(output)
    return overall


def export_package(output):
    """Export only registered identities, numeric diagnostics and sanitized review outcomes"""
    from tinysr.evaluation.export import public_report

    output = Path(output)
    raw = _read(output / "comparison.json")
    from tinysr import __version__

    statuses = {
        "pending_inference",
        "inference_partial",
        "inference_complete_review_pending",
    }
    public = {
        "schema": "tinysr.quality_metrics.v1",
        "software_version": __version__,
        "scene_count": int(raw["scene_count"]),
        "status": raw["status"] if raw["status"] in statuses else "unknown",
        "camera_hr_ground_truth": False,
        "timing_scope": "diagnostic single passes with model-specific stage boundaries; no latency ranking",
        "candidates": {
            n: s
            for n, s in raw["candidates"].items()
            if n in CANDIDATES and s in ("pending", "failed", "complete")
        },
        "rows": [],
        "models": {},
    }
    numeric = {
        "scene_index",
        "wall_ms",
        "process_wall_ms",
        "composition_ms",
        "peak_cuda_allocated_bytes",
        "peak_cuda_reserved_bytes",
    }
    for row in raw["rows"]:
        if row.get("model") in CANDIDATES:
            clean = {"model": row["model"]}
            clean.update(
                {
                    k: v
                    for k, v in row.items()
                    if k in numeric
                    and (
                        v is None
                        or type(v) in (int, float)
                        and np.isfinite(v)
                        and v >= 0
                    )
                }
            )
            if row.get("reused") is True:
                clean["reused"] = True
            public["rows"].append(clean)
    for name, meta in raw["models"].items():
        if name not in CANDIDATES:
            continue
        clean = {
            k: v
            for k, v in meta.items()
            if k
            in (
                "parameters",
                "file_bytes",
                "seed",
                "steps",
                "text_encoder_tensors_loaded",
            )
            and type(v) == int
            and v >= 0
        }
        for field in ("checkpoint_sha256", "base_checkpoint_sha256"):
            digest = meta.get(field, "")
            if (
                isinstance(digest, str)
                and len(digest) == 64
                and all(c in "0123456789abcdef" for c in digest)
            ):
                clean[field] = digest
        if meta.get("precision") in ("fp32", "fp16", "mixed"):
            clean["precision"] = meta["precision"]
        if meta.get("text_encoder_initialization") == "sdxl_base":
            clean["text_encoder_initialization"] = "sdxl_base"
        public["models"][name] = clean
    review = output / "review_summary.json"
    if review.exists():
        summary = _read(review)
        public["review"] = public_report(summary)
        public["review"]["criteria"] = {
            k: public_report(v)
            for k, v in summary.get("criteria", {}).items()
            if k in CRITERIA[1:]
        }
        public["status"] = (
            "review_complete" if summary["status"] == "complete" else "review_pending"
        )
    from tinysr.evaluation.quality_control import score_controls

    control = score_controls(output)
    if control is not None:
        public["synthetic_validation"] = control
    destination = output / "metrics_only.zip"
    temporary = destination.with_suffix(".tmp")
    try:
        with zipfile.ZipFile(temporary, "x", zipfile.ZIP_DEFLATED) as archive:
            info = zipfile.ZipInfo("metrics.json")
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, json.dumps(public, indent=2, allow_nan=False))
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination
