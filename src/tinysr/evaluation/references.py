"""Scene validation, accelerator checks and RGB composition for reference review"""

import json
import platform
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from tinysr.common.io import sha256, write_json
from tinysr.common.device import select_device
from tinysr.evaluation.compare import load_scenes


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
