"""Compare complete validation faces using actual exported integer kernels"""

import argparse
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from tinysr.common.device import select_device
from tinysr.common.io import sha256, write_json
from tinysr.conversion.face import invoke
from tinysr.models.runtime import interpreter
from tinysr.training.campaign_metrics import AlexLPIPS
from tinysr.training.quality_study import datasets, read_study


def evaluate(study, models, output, device="cpu", count=None, threads=4):
    """Keep the accepted INT8 baseline and score full faces without artificial tile borders"""
    study, output = Path(study), Path(output)
    cfg = read_study(study)
    if threads < 1:
        raise ValueError("Use at least one integer inference thread")
    _, validation = datasets(cfg)
    total = len(validation) if count is None else min(count, len(validation))
    if total < 1:
        raise ValueError("Select at least one validation face")
    paths = dict(item.split("=", 1) for item in models)
    required = {"accepted", "ordinary", "qat", "distill", "distill_qat"}
    if set(paths) != required:
        raise ValueError(
            "Supply accepted=FILE and one actual INT8 export for each of the four arms"
        )
    identity = {
        "study_sha256": sha256(study / "study.json"),
        "count": total,
        "threads": threads,
        "code_sha256": sha256(__file__),
        "models": {name: sha256(path) for name, path in paths.items()},
    }
    output.mkdir(parents=True, exist_ok=True)
    if (output / "identity.json").exists():
        if json.loads((output / "identity.json").read_text()) != identity:
            raise ValueError("Evaluation inputs changed; use a new output directory")
    else:
        write_json(output / "identity.json", identity)
    records_path = output / "records.json"
    rows = json.loads(records_path.read_text()) if records_path.exists() else []
    done = {(r["model"], r["mode"], r["index"]) for r in rows}
    device = select_device(device)
    metric = AlexLPIPS(Path(cfg["vgg"]).parent).to(device).eval()
    for name, path in paths.items():
        runtime = interpreter(path, threads=threads)
        runtime_module = type(runtime).__module__
        if any(
            np.issubdtype(t["dtype"], np.floating) for t in runtime.get_tensor_details()
        ):
            raise ValueError("Floating tensors remain in a comparison model")
        details = runtime.get_input_details()[0]
        if (
            details["dtype"] != np.int8
            or runtime.get_output_details()[0]["dtype"] != np.int8
        ):
            raise ValueError(
                "Every comparison model must have signed INT8 input and output"
            )
        # resize the graph for whole-face evaluation instead of stitching small benchmark tiles
        runtime.resize_tensor_input(
            details["index"],
            [1, cfg["model"]["input_size"], cfg["model"]["input_size"], 3],
            strict=False,
        )
        runtime.allocate_tensors()
        for mode in ("direct", "two_step"):
            for index in range(total):
                if (name, mode, index) in done:
                    continue
                low, base, high = validation[index, 0, mode]
                correction = invoke(runtime, low.permute(1, 2, 0).numpy()[None])[0]
                expected_shape = tuple(high.permute(1, 2, 0).shape)
                if correction.shape != expected_shape:
                    raise ValueError("An export has incompatible output geometry")
                prediction = (
                    base + torch.from_numpy(correction.transpose(2, 0, 1).copy())
                ).clamp(0, 1)
                with torch.no_grad():
                    lpips = float(
                        metric(prediction[None].to(device), high[None].to(device))
                    )
                rows.append(
                    {
                        "model": name,
                        "mode": mode,
                        "index": index,
                        "l1": float((prediction - high).abs().mean()),
                        "lpips": lpips,
                        "psnr": -10
                        * math.log10(
                            max(float((prediction - high).square().mean()), 1e-12)
                        ),
                    }
                )
                if index < 3:
                    folder = output / "local_only" / mode / f"sample_{index + 1:03}"
                    folder.mkdir(parents=True, exist_ok=True)
                    for label, value in (
                        (name, prediction),
                        ("bicubic", base),
                        ("reference", high),
                    ):
                        Image.fromarray(
                            value.mul(255).round().byte().permute(1, 2, 0).numpy()
                        ).save(folder / (label + ".png"))
                write_json(records_path, rows)
                print(f"INT8 {name} {mode}: {index + 1}/{total}", flush=True)
        del runtime
    summary = []
    for name in paths:
        for mode in ("direct", "two_step"):
            selected = [r for r in rows if r["model"] == name and r["mode"] == mode]
            summary.append(
                {
                    "model": name,
                    "mode": mode,
                    "images": len(selected),
                    **{
                        k: sum(r[k] for r in selected) / len(selected)
                        for k in ("l1", "lpips", "psnr")
                    },
                }
            )
    report = {
        "schema": "tinysr.quality_integer.v1",
        "validation_images": total,
        "complete_validation_set": total == len(validation),
        "summary": summary,
        "actual_integer_kernels": True,
        "threads": threads,
        "runtime_module": runtime_module,
        "camera_verified": False,
    }
    write_json(output / "report.json", report)
    with zipfile.ZipFile(
        output / "metrics_only.zip", "w", zipfile.ZIP_DEFLATED
    ) as archive:
        archive.writestr("metrics.json", json.dumps(report, indent=2, allow_nan=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--models", nargs=5, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--count", type=int)
    parser.add_argument("--threads", type=int, default=4)
    evaluate(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
