"""Controlled reconstruction of deliberately reduced photograph crops"""

import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from tinysr.camera.alignment import pixel_aligned_crop, crop_from_face
from tinysr.camera.faces import DEFAULT_MODEL, detect_faces
from tinysr.models.face_inference import load_predictor, reconstruct


REDUCTIONS = (1.25, 1.5, 2.0, 3.0, 4.0, 8.0)


def input_side(side, reduction):
    """Round a selected per-dimension reduction to an actual whole-pixel input"""
    if reduction not in REDUCTIONS:
        raise ValueError("Choose reduction 1.25, 1.5, 2, 3, 4 or 8")
    return max(2, int(np.floor(side / reduction + 0.5)))


def reference_crop(source, crop, *, multiple=8):
    """Extract original pixels without rotation, enlargement or invented borders"""
    square = pixel_aligned_crop(crop)
    side = int(square.axis[0] * 2)
    left = int(round(square.center[0] - (side - 1) / 2))
    top = int(round(square.center[1] - (side - 1) / 2))
    if not isinstance(multiple, int) or multiple < 1:
        raise ValueError('Crop multiple must be a positive integer')
    # legacy comparisons retain 8-pixel alignment; full-output review needs none
    extent = side // multiple * multiple
    left += (side - extent) // 2
    top += (side - extent) // 2
    if not 64 <= extent <= 1024:
        raise ValueError("Select a square between 64 and 1024 source pixels wide")
    if left < 0 or top < 0 or left + extent > source.width or top + extent > source.height:
        raise ValueError("Crop extends outside the photo; draw a smaller square inside the image")
    box = (left, top, left + extent, top + extent)
    return source.convert("RGB").crop(box), box


def scores(image, reference):
    """Measure the entire matched crop in RGB units normalized to zero through one"""
    error = (np.asarray(image, dtype=np.float64) - np.asarray(reference, dtype=np.float64)) / 255
    mse = float(np.mean(error ** 2))
    return {"l1": float(np.mean(abs(error))),
            "psnr_rgb": float(-10 * np.log10(mse)) if mse else None,
            "exact_match": mse == 0}


def compare(source, crop, predict, *, reduction=2.0):
    """Return labeled comparison pixels and measurements without writing files"""
    reference, box = reference_crop(source, crop)
    side = reference.width
    count = input_side(side, reduction)
    low = reference.resize((count, count), Image.Resampling.BICUBIC)
    bicubic = low.resize(reference.size, Image.Resampling.BICUBIC)
    model = reconstruct(low, predict)
    network_side = model.width
    # the fixed 8x network is evaluated at the reference dimensions for every level
    if model.size != reference.size:
        model = model.resize(reference.size, Image.Resampling.LANCZOS)
    images = {"reference": reference, "input": low, "bicubic": bicubic, "model": model}
    panel = max(320, side)
    sheet = Image.new("RGB", (panel * 2, (panel + 32) * 2), "white")
    draw = ImageDraw.Draw(sheet)
    panels = [("Reference: original pixels", reference),
              (f"{reduction:g}x reduction: {low.width}x{low.height}", low.resize(reference.size, Image.Resampling.NEAREST)),
              ("Bicubic reconstruction", bicubic), (f"FaceSR {getattr(predict, 'scale', 8)}x, resized to reference", model)]
    for index, (label, image) in enumerate(panels):
        x, y = index % 2 * panel, index // 2 * (panel + 32)
        draw.text((x + 3, y + 3), label, fill="black")
        sheet.paste(image.resize((panel, panel), Image.Resampling.NEAREST), (x, y + 32))
    images["comparison"] = sheet
    metrics = {"status": "complete", "reference_side": side, "input_side": low.width,
               "requested_reduction": float(reduction), "actual_reduction": side / low.width,
               "network_output_side": network_side,
               "output_resampling": "none" if network_side == side else "Pillow Lanczos",
               "bicubic": scores(bicubic, reference), "model": scores(model, reference)}
    return images, metrics, box


def save_comparison(directory, source, crop, predict, identity, *, reduction=2.0):
    """Save private image products and local provenance into a new directory"""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    images, metrics, box = compare(source, crop, predict, reduction=reduction)
    for name, image in images.items():
        image.save(directory / f"{name}.png")
    # crop coordinates and model identity stay in the private local report
    local = {"metrics": metrics, "source_box": box, "model": identity}
    (directory / "report.json").write_text(json.dumps(local, indent=2), encoding="utf-8")
    return images["comparison"], metrics


def run(photos, checkpoint, output, device="auto", detector=DEFAULT_MODEL, roi=None, reduction=2.0):
    """Evaluate every explicitly supplied photo and retain failed cases in the report"""
    input_side(128, reduction)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    predict, identity = load_predictor(checkpoint, device)
    rows = []
    for number, path in enumerate(photos, 1):
        sample = f"sample_{number:03}"
        try:
            with Image.open(path) as opened:
                source = ImageOps.exif_transpose(opened).convert("RGB")
            if roi is None:
                faces = detect_faces(source, detector)
                if len(faces) != 1:
                    raise ValueError("Expected one face; use the viewer to choose a face or manual crop")
                crop = crop_from_face(faces[0])
            else:
                from tinysr.camera.alignment import crop_from_rectangle
                crop = crop_from_rectangle(roi)
            _, row = save_comparison(output / "local_only" / sample, source, crop, predict, identity, reduction=reduction)
        except Exception as error:
            row = {"status": "failed"}
            private = output / "local_only" / sample
            private.mkdir(parents=True, exist_ok=True)
            (private / "error.txt").write_text(str(error), encoding="utf-8")
            print(f"{sample}: failed; see local_only/{sample}/error.txt", flush=True)
        else:
            print(f"{sample}: {row['input_side']} -> {row['reference_side']} pixels", flush=True)
        private = output / "local_only" / sample
        private.mkdir(parents=True, exist_ok=True)
        (private / "source.txt").write_text(str(Path(path).resolve()), encoding="utf-8")
        rows.append({"sample": sample, **row})
    report = export_metrics(output, rows, reduction=reduction)
    print(f"Results: {output}", flush=True)
    return report


def export_metrics(output, rows, *, reduction=2.0):
    """Export an explicit allowlist of anonymous measurements for GUI and CLI"""
    output = Path(output)
    rows = [{k: row[k] for k in ("sample", "status", "reference_side", "input_side", "requested_reduction", "actual_reduction", "network_output_side", "output_resampling", "bicubic", "model") if k in row}
            for row in rows]
    report = {"schema": "tinysr.reconstruction.v2", "network_scale": 8, "requested_reduction": float(reduction),
              "observation": "bicubic reduction of original photograph crop",
              "execution": "desktop", "status": "complete" if all(r['status'] == 'complete' for r in rows) else "partial",
              "samples": rows}
    # export only anonymous metrics, never photos, paths, crop coordinates or hashes
    with zipfile.ZipFile(output / "metrics_only.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("metrics.json", json.dumps(report, indent=2))
    return report
