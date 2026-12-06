"""Matched local reconstruction and retained-resolution enlargement comparisons"""

import json
from pathlib import Path
import zipfile

from PIL import Image, ImageDraw

from tinysr.camera.alignment import crop_from_face, crop_from_rectangle
from tinysr.camera.faces import detect_faces
from tinysr.models.face_inference import load_predictor, reconstruct
from tinysr.evaluation.photo_review import load_photo, reference_crop, scores


def crop_outputs(reference, predict, *, enlarge_only=False):
    """Preserve raw enlarged output for native and 2x-reduced 8x experiments"""
    scale = getattr(predict, "scale", 8)
    if enlarge_only:
        # feed the original crop directly to the network without reducing it first
        model = reconstruct(reference, predict)
        return {
            f"native_{scale}x": (
                reference,
                reference.resize(model.size, Image.Resampling.BICUBIC),
                model,
                None,
            )
        }
    if scale == 3:
        # trim only the right/bottom edge so three-times output matches real pixels exactly
        side = reference.width // 3 * 3
        ref = reference.crop((0, 0, side, side))
        low = ref.resize((side // 3,) * 2, Image.Resampling.BICUBIC)
        result = reconstruct(low, predict)
        return {
            "recover_3x": (
                low,
                low.resize(ref.size, Image.Resampling.BICUBIC),
                result,
                ref,
            )
        }
    half = reference.resize((reference.width // 2,) * 2, Image.Resampling.BICUBIC)
    native, reduced = reconstruct(reference, predict), reconstruct(half, predict)
    # references are unavailable beyond the captured photograph's native resolution
    return {
        "native_8x": (
            reference,
            reference.resize(native.size, Image.Resampling.BICUBIC),
            native,
            None,
        ),
        "reduced_2_then_8x": (
            half,
            half.resize(reduced.size, Image.Resampling.BICUBIC),
            reduced,
            None,
        ),
    }


def local_review(photos, checkpoint, output, device="auto", roi=None):
    """Run all selected photos locally without exporting private images or paths"""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    predict, identity = load_predictor(checkpoint, device)
    rows = []
    for index, path in enumerate(photos, 1):
        sample = f"sample_{index:03}"
        folder = output / "local_only" / sample
        folder.mkdir(parents=True)
        (folder / "source.txt").write_text(str(Path(path).resolve()), encoding="utf-8")
        try:
            source = load_photo(path)
            if roi is None:
                faces = detect_faces(source)
                if len(faces) != 1:
                    raise ValueError(
                        "Expected one face; use a manual --roi for this image"
                    )
                crop = crop_from_face(faces[0])
            else:
                crop = crop_from_rectangle(roi)
            reference, box = reference_crop(source, crop, multiple=1)
            if reference.width > 512:
                raise ValueError(
                    "Choose a crop no wider than 512 for full 8x output review"
                )
            (folder / "provenance.json").write_text(
                json.dumps({"identity": identity, "box": box}), encoding="utf-8"
            )
            rows.extend(render_case(reference, predict, folder, sample))
        except Exception as error:
            (folder / "error.txt").write_text(str(error), encoding="utf-8")
            rows.append({"sample": sample, "status": "failed"})
            print(
                f"{sample}: failed; inspect local_only/{sample}/error.txt", flush=True
            )
    return export_review(output, rows, identity["scale"])


def render_case(reference, predict, folder, sample, *, enlarge_only=False):
    """Save full-resolution outputs once for both GUI and batch review"""
    rows = []
    reference.save(folder / "original_crop.png")
    for task, (low, baseline, model, truth) in crop_outputs(
        reference, predict, enlarge_only=enlarge_only
    ).items():
        low.save(folder / f"{task}_input.png")
        baseline.save(folder / f"{task}_bicubic.png")
        model.save(folder / f"{task}_model.png")
        original_enlarged = reference.resize(model.size, Image.Resampling.BICUBIC)
        if truth is not None:
            truth.save(folder / f"{task}_reference.png")
        else:
            original_enlarged.save(folder / f"{task}_original_enlarged.png")
        images = [baseline, model, truth if truth else original_enlarged]
        sizes = f"{low.width}x{low.height} -> {model.width}x{model.height}"
        labels = [
            f"Ordinary enlargement (bicubic)\n{sizes}",
            f"Selected model\n{sizes}",
            (
                "Original crop: reference"
                if truth
                else "Original crop: ordinary enlargement"
            )
            + f"\n{reference.width}x{reference.height} -> {model.width}x{model.height}",
        ]
        # a small overview is additional to the separately saved full-resolution outputs
        panel = max(384, min(512, model.width))
        sheet = Image.new("RGB", (panel * 3, panel + 56), "white")
        draw = ImageDraw.Draw(sheet)
        for column, (image, label) in enumerate(zip(images, labels)):
            draw.text((column * panel + 2, 2), label, fill="black")
            sheet.paste(
                image.resize((panel, panel), Image.Resampling.LANCZOS),
                (column * panel, 56),
            )
        sheet.save(folder / f"{task}_overview.png")
        row = {
            "sample": sample,
            "task": task,
            "status": "complete",
            "input_side": low.width,
            "output_side": model.width,
            "has_hr_reference": truth is not None,
        }
        if truth:
            row.update(
                {"bicubic": scores(baseline, truth), "model": scores(model, truth)}
            )
        rows.append(row)
    return rows


def selected_review(
    source, crop, checkpoint, output, device="auto", *, enlarge_only=False
):
    """Review the current viewer selection using exactly the same rendering API"""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    folder = output / "local_only/sample_001"
    folder.mkdir(parents=True)
    predict, identity = load_predictor(checkpoint, device)
    reference, box = reference_crop(source, crop, multiple=1)
    if reference.width > 512:
        raise ValueError("Choose a reference no wider than 512 for full-output review")
    (folder / "provenance.json").write_text(
        json.dumps({"identity": identity, "box": box}), encoding="utf-8"
    )
    rows = render_case(
        reference, predict, folder, "sample_001", enlarge_only=enlarge_only
    )
    export_review(output, rows, identity["scale"])
    task = (
        f"native_{identity['scale']}x"
        if enlarge_only
        else "recover_3x" if identity["scale"] == 3 else "reduced_2_then_8x"
    )
    with Image.open(folder / f"{task}_overview.png") as image:
        return image.convert("RGB"), output


def export_review(output, rows, scale):
    """Keep local photographs outside the anonymous review archive"""
    public = {
        "schema": "tinysr.campaign_review.v1",
        "scale": scale,
        "samples": rows,
        "status": (
            "complete" if all(r["status"] == "complete" for r in rows) else "partial"
        ),
    }
    with zipfile.ZipFile(
        Path(output) / "metrics_only.zip", "w", zipfile.ZIP_DEFLATED
    ) as archive:
        archive.writestr(
            zipfile.ZipInfo("metrics.json"),
            json.dumps(public, indent=2, allow_nan=False),
        )
    return public
