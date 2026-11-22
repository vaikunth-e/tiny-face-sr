"""Quality-first reference comparison with local images and sanitized result packages"""

import csv, itertools, json, platform, random, time, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from tinysr.common.io import sha256, write_json
from tinysr.common.device import select_device
from tinysr.models.references import REFERENCES, ReferenceRGB
from tinysr.models.registry import model_records, selected_artifact
from tinysr.models.runtime import TorchResidual
from tinysr.evaluation.compare import load_scenes, resolve, comparison_sheet
from tinysr.evaluation.compose import compose, cost

MODEL_IDS = {"C16", *REFERENCES}


def freeze_one(source, roi, output):
    """Freeze one explicitly confirmed face scene without moving the source image"""
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new frozen scene file")
    row = {
        "scene_id": "scene_001",
        "source": str(source),
        "source_sha256_local": sha256(source),
        "roi": list(roi),
        "face_confirmed_by_operator": True,
    }
    document = {"schema": "tinysr.scenes.v1", "scenes": [row]}
    temporary = output.with_suffix(".validation.json")
    if temporary.exists():
        raise FileExistsError("Validation file already exists")
    try:
        write_json(temporary, document)
        load_scenes(temporary)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def preflight(output, device="cuda"):
    """Exercise real convolution on the requested accelerator and retain local diagnostics"""
    import torch

    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a new preflight report")
    report = {
        "schema": "tinysr.reference_preflight.v1",
        "status": "failed",
        "local_only": True,
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "cuda_build": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
    }
    try:
        selected = select_device(device)
        layer = torch.nn.Conv2d(3, 8, 3, padding=1).to(selected)
        with torch.inference_mode():
            y = layer(torch.zeros(1, 3, 32, 32, device=selected))
        if not torch.isfinite(y).all():
            raise RuntimeError("Nonfinite accelerator witness")
        if selected.startswith("cuda"):
            torch.cuda.synchronize(selected)
            report["device_name"] = torch.cuda.get_device_name(selected)
        report.update(
            {"status": "passed", "device": selected, "convolution_witness_passed": True}
        )
        print("Preflight passed on", selected, flush=True)
    except Exception as exc:
        report["error_local"] = repr(exc)
        raise
    finally:
        write_json(output, report)
        with zipfile.ZipFile(
            output.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED
        ) as z:
            info = zipfile.ZipInfo("preflight.json")
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(
                info,
                json.dumps(
                    {
                        "status": report["status"],
                        "cuda_available": report["cuda_available"],
                        "convolution_witness_passed": report.get(
                            "convolution_witness_passed", False
                        ),
                    }
                ),
            )
    return report


def compose_rgb(baseline, prediction, roi):
    """Blend direct RGB into the identical ROI without treating it as a residual"""
    from tinysr.common.geometry import clamp

    base = np.asarray(baseline, dtype=np.uint8)
    prediction = np.asarray(prediction)
    if (
        base.shape != (960, 1280, 3)
        or prediction.shape != base.shape
        or tuple(roi) != clamp(roi)
    ):
        raise ValueError("Reference ROI or frame geometry mismatch")
    if not np.isfinite(prediction).all():
        raise ValueError("Nonfinite RGB prediction")
    x, y, w, h = roi
    xa, ya, xb, yb = x * 4, y * 4, (x + w) * 4, (y + h) * 4
    gy, gx = np.ogrid[ya:yb, xa:xb]
    distance = np.minimum(
        np.minimum(gx - xa, xb - 1 - gx), np.minimum(gy - ya, yb - 1 - gy)
    )
    alpha = np.clip(distance / 16, 0, 1)[..., None]
    output = base.copy()
    mixed = (
        base[ya:yb, xa:xb].astype(np.float32) * (1 - alpha)
        + prediction[ya:yb, xa:xb] * alpha
    )
    output[ya:yb, xa:xb] = np.clip(np.floor(mixed + 0.5), 0, 255).astype(np.uint8)
    return Image.fromarray(output)


def results_package(folder, destination=None):
    """Write only allowlisted numeric observations and review aggregates, including on failure"""
    from tinysr.evaluation.export import public_report

    folder = Path(folder)
    destination = Path(destination) if destination else folder / "metrics_only.zip"
    raw = json.loads((folder / "comparison.json").read_text())
    public = {
        "schema": "tinysr.reference_metrics.v1",
        "status": (
            raw.get("status")
            if raw.get("status") in ("inference_complete_review_pending", "failed")
            else "unknown"
        ),
        "scene_count": int(raw.get("scene_count", 0)),
        "camera_hr_ground_truth": False,
        "face_enhancement": False,
        "reference_inference_scope": "whole_frame",
        "comparison_scope": "same_roi_and_boundary_fade",
        "timing_scope": "wall_ms covers forward and tensor transfer; composition_ms is separate; no repeated-run latency distribution",
        "rows": [],
        "models": {},
    }
    numeric = {
        "scene_index",
        "wall_ms",
        "composition_ms",
        "tiles",
        "peak_cuda_allocated_bytes",
        "peak_cuda_reserved_bytes",
    }
    for row in raw.get("rows", []):
        if row.get("model") not in MODEL_IDS:
            continue
        safe = {"model": row["model"]}
        safe.update(
            {
                k: v
                for k, v in row.items()
                if k in numeric and (v is None or type(v) in (int, float))
            }
        )
        public["rows"].append(safe)
    for name, meta in raw.get("models", {}).items():
        if name not in MODEL_IDS:
            continue
        safe = {
            k: v
            for k, v in meta.items()
            if k in {"file_bytes", "parameters", "channels"} and type(v) == int
        }
        for field, allowed in [
            ("precision", {"fp32", "fp16"}),
            ("semantics", {"direct_rgb", "normalized_rgb_residual"}),
        ]:
            if meta.get(field) in allowed:
                safe[field] = meta[field]
        identity = meta.get("checkpoint_sha256", meta.get("model_sha256", ""))
        if (
            isinstance(identity, str)
            and len(identity) == 64
            and all(c in "0123456789abcdef" for c in identity)
        ):
            safe["checkpoint_sha256"] = identity
        public["models"][name] = safe
    if raw.get("failure_stage") in {
        "validation",
        "C16",
        "review_preparation",
        *REFERENCES,
    }:
        public["failure_stage"] = raw["failure_stage"]
    review = folder / "review_summary.json"
    if review.exists():
        public["review"] = public_report(json.loads(review.read_text()))
        # reviewed exports must not retain the inference-only pending status
        if public["status"] != "failed":
            public["status"] = (
                "review_complete" if public["review"]["review_complete"] else "review_pending"
            )
    temporary = destination.with_suffix(".tmp")
    if temporary.exists():
        raise FileExistsError("Another metrics export is in progress")
    try:
        with zipfile.ZipFile(temporary, "x", zipfile.ZIP_DEFLATED) as z:
            info = zipfile.ZipInfo("metrics.json")
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, json.dumps(public, indent=2, allow_nan=False))
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def compare_references(scenes, cache, output, device="cuda", precision="fp32"):
    """Evaluate sequential models without holding multiple networks in GPU memory"""
    import torch

    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a new reference run directory")
    output.mkdir(parents=True)
    local = output / "local_only"
    local.mkdir()
    report = {
        "schema": "tinysr.reference_comparison.v1",
        "status": "failed",
        "scene_count": 0,
        "models": {},
        "rows": [],
        "quality_conclusion": None,
        "camera_hr_ground_truth": False,
    }
    current = "validation"
    try:
        data, base = load_scenes(scenes)
        selected = select_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        report["scene_count"] = len(data["scenes"])
        write_json(local / "frozen_scenes.json", data)
        cases = []
        for index, row in enumerate(data["scenes"], 1):
            folder = local / row["scene_id"]
            folder.mkdir()
            with Image.open(resolve(base, row["source"])) as im:
                source = im.convert("RGB")
            if row.get("camera_bicubic"):
                with Image.open(resolve(base, row["camera_bicubic"]["path"])) as im:
                    baseline = im.convert("RGB")
            else:
                baseline = source.resize((1280, 960), Image.Resampling.BICUBIC)
            baseline.save(folder / "bicubic.png")
            source.save(folder / "source_qvga.png")
            cases.append((index, row, folder, source, baseline))
        current = "C16"
        record = next(r for r in model_records() if r["id"] == "C16")
        adapter = TorchResidual(
            selected_artifact(record, "best.pt"), record["channels"], device=selected
        )
        report["models"]["C16"] = {
            **adapter.metadata,
            "parameters": cost(16)["parameters"],
            "precision": "fp32",
            "semantics": "normalized_rgb_residual",
        }
        for index, row, folder, source, baseline in cases:
            print("Running C16, scene", index, flush=True)
            if selected.startswith("cuda"):
                torch.cuda.synchronize(selected)
                torch.cuda.reset_peak_memory_stats(selected)
            begin = time.perf_counter()
            image, stats = compose(source, baseline, row["roi"], adapter.predict)
            if selected.startswith("cuda"):
                torch.cuda.synchronize(selected)
            elapsed_ms = (time.perf_counter() - begin) * 1000
            inference_ms = sum(stats["desktop_tile_inference_ms"])
            image.save(folder / "C16.png")
            report["rows"].append(
                {
                    "model": "C16",
                    "scene_index": index,
                    "wall_ms": inference_ms,
                    "composition_ms": max(0.0, elapsed_ms - inference_ms),
                    "tiles": stats["tiles"],
                    "peak_cuda_allocated_bytes": (
                        torch.cuda.max_memory_allocated(selected)
                        if selected.startswith("cuda")
                        else None
                    ),
                }
            )
        del adapter
        if selected.startswith("cuda"):
            torch.cuda.empty_cache()
        for name in REFERENCES:
            current = name
            print("Loading", name, flush=True)
            adapter = ReferenceRGB(name, cache, selected, precision)
            report["models"][name] = adapter.metadata
            for index, row, folder, source, baseline in cases:
                print("Running", name, "scene", index, flush=True)
                rgb, stats = adapter.predict(source)
                Image.fromarray(rgb).save(folder / (name + "_whole_frame.png"))
                begin = time.perf_counter()
                image = compose_rgb(baseline, rgb, row["roi"])
                stats["composition_ms"] = (time.perf_counter() - begin) * 1000
                image.save(folder / (name + ".png"))
                report["rows"].append({"model": name, "scene_index": index, **stats})
            del adapter
            if selected.startswith("cuda"):
                torch.cuda.empty_cache()
        current = "review_preparation"
        rng = random.Random(1337)
        keys = []
        ratings = []
        counter = 0
        candidates = ["bicubic", "C16", *REFERENCES]
        for index, row, folder, source, baseline in cases:
            pairs = list(itertools.combinations(candidates, 2))
            rng.shuffle(pairs)
            for first, second in pairs:
                a, b = (first, second) if rng.randrange(2) == 0 else (second, first)
                counter += 1
                pid = "pair_" + str(counter).zfill(4)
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
                        "preference": "",
                        "objectionable_artifact_A": "",
                        "objectionable_artifact_B": "",
                    }
                )
        write_json(local / "blind_key.json", keys)
        with (local / "review.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(ratings[0]))
            writer.writeheader()
            writer.writerows(ratings)
        report["status"] = "inference_complete_review_pending"
    except Exception as exc:
        report["failure_stage"] = current
        write_json(local / "failure.json", {"stage": current, "error_local": repr(exc)})
        raise
    finally:
        write_json(output / "comparison.json", report)
        results_package(output)
    return report
