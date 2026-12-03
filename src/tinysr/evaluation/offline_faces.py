"""Clean FFHQ controls through the desktop detector and face compositor"""

import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image, ImageDraw

from tinysr.camera.alignment import (
    crop_from_face,
    compose_aligned,
    pixel_aligned_crop,
    crop_from_rectangle,
)
from tinysr.camera.faces import detect_faces, DEFAULT_MODEL
from tinysr.common.io import sha256

from tinysr.models.face_inference import load_predictor, reconstruct

POSITIONS = {"center": (96, 56), "offset": (24, 80)}


def frame_pair(original, position):
    """Embed one LR observation and its native HR truth at matching pixel edges"""
    if original.size != (1024, 1024):
        raise ValueError("Expected a genuine 1024x1024 original")
    x, y = position
    if not (0 <= x <= 192 and 0 <= y <= 112):
        raise ValueError("The 128-pixel insert must fit inside QVGA")
    low = original.resize((128, 128), Image.Resampling.BICUBIC)
    frame = Image.new("RGB", (320, 240), (32, 32, 32))
    truth = Image.new("RGB", (2560, 1920), (32, 32, 32))
    frame.paste(low, (x, y))
    truth.paste(original, (x * 8, y * 8))
    return low, frame, truth


def score(image, reference, margin=32):
    """Score a shared central region, excluding the artificial insert boundary"""
    if image.size != (1024, 1024) or reference.size != image.size:
        raise ValueError("Scores require matched 1024-square views")
    if not 0 < margin < 512:
        raise ValueError("Score margin must leave a nonempty central region")
    a = np.asarray(image, dtype=np.float64)[margin:-margin, margin:-margin] / 255
    b = np.asarray(reference, dtype=np.float64)[margin:-margin, margin:-margin] / 255
    error = a - b
    return {
        "l1": float(np.abs(error).mean()),
        "psnr_rgb": float(-10 * np.log10(max(float((error**2).mean()), 1e-12))),
    }


def sheet(images, labels):
    """Keep comparisons at native pixel scale with explicit panel labels"""
    width, height = images[0].size
    result = Image.new("RGB", (width * len(images), height + 32), "white")
    draw = ImageDraw.Draw(result)
    for index, (image, label) in enumerate(zip(images, labels)):
        if image.size != (width, height):
            raise ValueError("Comparison panels must have equal dimensions")
        result.paste(image, (index * width, 32))
        draw.text((index * width + 8, 8), label, fill="black")
    return result


def select_rows(data, count):
    """Use only validated, portable validation rows from the prepared bundle"""
    if not 1 <= count <= 100:
        raise ValueError("Choose between 1 and 100 validation images")
    document = json.loads((data / "pairs.json").read_text())
    if document.get("schema") != "tinysr.face_pairs.v1":
        raise ValueError("Use the dataset produced by face-sr prepare")
    rows = document["rows"]
    if len({int(row["id"]) for row in rows}) != len(rows):
        raise ValueError("Duplicate image IDs in prepared bundle")
    chosen = sorted(
        (r for r in rows if r["split"] == "val"), key=lambda r: int(r["id"])
    )[:count]
    if len(chosen) != count:
        raise ValueError("Not enough validation images in this bundle")
    for row in chosen:
        path = Path(row["path"])
        if (
            path.is_absolute()
            or ".." in path.parts
            or not (data / path).resolve().is_relative_to(data.resolve())
        ):
            raise ValueError("Prepared image must remain inside the dataset")
        if sha256(data / path) != row["sha256"]:
            raise ValueError("Prepared validation image has changed")
    return chosen


def run(
    data,
    checkpoint,
    output,
    count=6,
    device="auto",
    detector=DEFAULT_MODEL,
    crop_comparison=False,
):
    """Save clean controls and explicit pipeline outcomes without camera access"""
    data, checkpoint, output = Path(data), Path(checkpoint), Path(output)
    rows = select_rows(data, count)
    if output.exists():
        raise FileExistsError("Choose a new review output directory")
    # verify the detector before creating an output that could look complete
    from tinysr.camera.faces import verify_detector

    verify_detector(detector)
    predict, identity = load_predictor(checkpoint, device)
    output.mkdir(parents=True)
    exports = []

    def save(image, name, share=True):
        """Save one named output and explicitly mark whether it belongs in the shareable archive"""
        image.save(output / name)
        if share:
            exports.append(name)

    def evaluate_crop(frame, crop, prefix, box, original):
        # all geometry arms share the exact same sampling and composition code
        """Sample and restore one crop through the same eight-times compositor"""
        canonical = crop.sample(frame, 128)
        save(canonical, f"{prefix}_model_input.png")
        restored = compose_aligned(frame, crop, predict, size=128, scale=8)
        save(restored, f"{prefix}_model.png", share=False)
        view = restored.crop(box)
        return view, {
            "model": score(view, original),
            "model_face_core": score(view, original, 256),
            "crop_center": list(crop.center),
            "crop_axis": list(crop.axis),
        }

    records = []
    for index, row in enumerate(rows, 1):
        name = f"sample_{index:03}"
        print(f"Review {index}/{count}: FFHQ {int(row['id']):05}", flush=True)
        with Image.open(data / row["path"]) as source:
            original = source.convert("RGB")
        low, _, _ = frame_pair(original, POSITIONS["center"])
        direct_base = low.resize((1024, 1024), Image.Resampling.BICUBIC)
        direct = reconstruct(low, predict)
        save(low, f"{name}_direct_input.png")
        save(
            sheet(
                [direct_base, direct, original],
                ["bicubic", "direct model", "original HR"],
            ),
            f"{name}_direct_sheet.png",
        )
        record = {
            "sample": name,
            "ffhq_id": int(row["id"]),
            "direct": {
                "bicubic": score(direct_base, original),
                "model": score(direct, original),
            },
            "positions": {},
        }
        for placement, (x, y) in POSITIONS.items():
            _, frame, truth = frame_pair(original, (x, y))
            prefix = f"{name}_{placement}"
            save(frame, f"{prefix}_input.png")
            faces = detect_faces(frame, detector)
            detection = frame.copy()
            draw = ImageDraw.Draw(detection)
            for number, face in enumerate(faces, 1):
                bx, by, bw, bh = face.box
                draw.rectangle((bx, by, bx + bw, by + bh), outline="yellow", width=2)
                draw.text((bx, by), str(number), fill="yellow")
                for px, py in face.landmarks:
                    draw.ellipse((px - 1, py - 1, px + 1, py + 1), fill="red")
            result = {"detection_count": len(faces), "status": "not_processed"}
            if len(faces) == 1:
                try:
                    crop = crop_from_face(faces[0])
                except ValueError as error:
                    result.update(status="invalid_geometry", reason=str(error))
                else:
                    draw.polygon(
                        [tuple(p) for p in crop.corners()], outline="cyan", width=2
                    )
                    base = frame.resize(truth.size, Image.Resampling.BICUBIC)
                    box = (x * 8, y * 8, (x + 128) * 8, (y + 128) * 8)
                    view, aligned = evaluate_crop(frame, crop, prefix, box, original)
                    save(base, f"{prefix}_bicubic.png", share=False)
                    save(truth, f"{prefix}_reference.png", share=False)
                    save(
                        sheet(
                            [base.crop(box), view, truth.crop(box)],
                            ["frame bicubic", "landmark pipeline", "original HR"],
                        ),
                        f"{prefix}_pipeline_sheet.png",
                    )
                    result.update(
                        status="processed",
                        bicubic=score(base.crop(box), original),
                        **aligned,
                    )
                    if crop_comparison:
                        pixel_crop = pixel_aligned_crop(crop)
                        draw.polygon(
                            [tuple(p) for p in pixel_crop.corners()],
                            outline="magenta",
                            width=2,
                        )
                        pixel_view, pixel = evaluate_crop(
                            frame, pixel_crop, f"{prefix}_pixel", box, original
                        )
                        # this diagnostic uses synthetic ground-truth geometry unavailable to real photos
                        known_crop = crop_from_rectangle((x, y, 128, 128))
                        known_view, known = evaluate_crop(
                            frame, known_crop, f"{prefix}_known_insert", box, original
                        )
                        known["max_rgb_difference_from_direct"] = int(
                            np.abs(
                                np.asarray(known_view, dtype=np.int16)[32:992, 32:992]
                                - np.asarray(direct, dtype=np.int16)[32:992, 32:992]
                            ).max()
                        )
                        known["control_passed"] = (
                            known["max_rgb_difference_from_direct"] <= 1
                        )
                        result["modes"] = {
                            "aligned": aligned,
                            "pixel": pixel,
                            "known_insert": known,
                        }
                        result["bicubic_face_core"] = score(
                            base.crop(box), original, 256
                        )
                        save(
                            sheet(
                                [view, pixel_view, original],
                                [
                                    "landmark aligned",
                                    "pixel-aligned square",
                                    "original HR",
                                ],
                            ),
                            f"{prefix}_crop_sheet.png",
                        )
            else:
                result["status"] = "no_face" if not faces else "multiple_faces"
            save(detection, f"{prefix}_detection.png")
            record["positions"][placement] = result
            print(f"  {placement}: {result['status']}", flush=True)
        records.append(record)
    report = {
        "schema": "tinysr.offline_faces.v2"
        if crop_comparison
        else "tinysr.offline_faces.v1",
        "status": "complete"
        if all(
            r["status"] == "processed"
            for sample in records
            for r in sample["positions"].values()
        )
        else "partial",
        "split": "validation",
        "synthetic_frame": True,
        "camera_measurement": False,
        "degradation": "Pillow bicubic 1024 to 128 only; no added blur, noise or JPEG",
        "score_region": "central 960x960 pixels of the original 1024x1024 insert",
        "panels": ["bicubic", "model", "original HR"],
        "model": identity,
        "samples": records,
    }
    if crop_comparison:
        report.update(
            crop_comparison=True,
            crop_panels=["aligned", "pixel", "original HR"],
            face_core_region="central 512x512 pixels of the original insert",
            known_insert_uses_ground_truth=True,
        )
        if any(
            not r["modes"]["known_insert"]["control_passed"]
            for sample in records
            for r in sample["positions"].values()
            if "modes" in r
        ):
            report["status"] = "control_failed"
            print(
                "Known-insert control differs from direct output; inspect metrics before comparing quality",
                flush=True,
            )
    (output / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    exports.append("metrics.json")
    # export only generated FFHQ diagnostics, never arbitrary files or checkpoints
    with zipfile.ZipFile(
        output / "ffhq_review.zip", "w", zipfile.ZIP_DEFLATED
    ) as archive:
        for name in exports:
            info = zipfile.ZipInfo(name)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, (output / name).read_bytes())
    print("Shareable FFHQ comparison:", output / "ffhq_review.zip", flush=True)
