"""Compare whole-model and split INT8 execution before a camera deployment test"""

import argparse
import json
from pathlib import Path
import time
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from tinysr.common.io import sha256
from tinysr.conversion.face_split import prepare
from tinysr.models.face_lite import model_description
from tinysr.models.face_split import SplitFace, resize
from tinysr.models.runtime import interpreter

DEFAULT_MODEL = "models/library/facesr-8x-residual-c64-b16-gan-int8-v1.tflite"


def encode(photo, detail):
    """Use the original export's normalized RGB input scale and zero point"""
    values = np.asarray(photo.convert("RGB"), dtype=np.float32)[None] / 255
    scale, zero = detail["quantization"]
    return np.clip(np.rint(values / scale + zero), -128, 127).astype(np.int8)


def render(photo, raw, detail):
    """Add the correction to one whole-image bicubic base in the existing RGB units"""
    size = (raw.shape[2], raw.shape[1])
    base = np.asarray(photo.resize(size, Image.Resampling.BICUBIC), dtype=np.float32)
    scale, zero = detail["quantization"]
    correction = (raw[0].astype(np.float32) - zero) * scale
    return Image.fromarray(np.clip(np.floor(base + correction * 255 + 0.5), 0, 255).astype(np.uint8))


def compare_case(full, split, photo):
    """Compare exact correction values, rendered pixels and crop-boundary bands"""
    inp, out = resize(full, (1, photo.height, photo.width, 3))
    encoded = encode(photo, inp)
    print(f"  Whole-model INT8 execution: {photo.width}x{photo.height}", flush=True)
    started = time.perf_counter()
    full.set_tensor(inp["index"], encoded)
    full.invoke()
    expected = full.get_tensor(out["index"])
    whole_seconds = time.perf_counter() - started

    def progress(done, total):
        if done == 1 or done == total or done % 8 == 0:
            print(f"  Enlargement regions: {done}/{total}", flush=True)

    print("  Whole-image features, then overlapping enlargement", flush=True)
    started = time.perf_counter()
    actual = split.raw(encoded, progress)
    split_seconds = time.perf_counter() - started
    split_output = split.components["enlargement"].get_output_details()[0]
    if out["quantization"] != split_output["quantization"] or out["dtype"] != split_output["dtype"]:
        raise ValueError("The split output units differ from the original export")
    difference = np.abs(expected.astype(np.int16) - actual.astype(np.int16))
    first, second = render(photo, expected, out), render(photo, actual, out)
    rendered = np.abs(np.asarray(first).astype(np.int16) - np.asarray(second).astype(np.int16))
    # check both the true outer edge and every retained-region join explicitly
    bands = np.zeros(difference.shape[1:3], dtype=bool)
    bands[:2] = bands[-2:] = True
    bands[:, :2] = bands[:, -2:] = True
    for y in range(split.core * 8, bands.shape[0], split.core * 8):
        bands[y-1:y+1] = True
    for x in range(split.core * 8, bands.shape[1], split.core * 8):
        bands[:, x-1:x+1] = True
    result = {"input_shape": [photo.height, photo.width, 3],
              "output_shape": list(expected.shape[1:]),
              "raw_equal": bool(np.array_equal(expected, actual)),
              "raw_max_absolute_error": int(difference.max()),
              "raw_mean_absolute_error": float(difference.mean()),
              "raw_disagreement_fraction": float(np.count_nonzero(difference) / difference.size),
              "boundary_max_absolute_error": int(difference[0, bands].max()),
              "rendered_max_absolute_error": int(rendered.max()),
              "rendered_mean_absolute_error": float(rendered.mean()),
              "desktop_whole_seconds": whole_seconds, "desktop_split_seconds": split_seconds,
              "camera_timing_measured": False}
    return result, first, second


def sheet(images, labels):
    """Show the reference, actual input enlarged and both rendered results side by side"""
    width, height = 256, 280
    canvas = Image.new("RGB", (width * len(images), height), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (image, label) in enumerate(zip(images, labels)):
        draw.text((index*width + 5, 5), label, fill="black")
        canvas.paste(image.resize((width,256), Image.Resampling.BICUBIC), (index*width,24))
    return canvas


def cases(images, count):
    """Read dataset photos in place or use anonymous synthetic inputs for an engineering check"""
    if images is None:
        rng = np.random.default_rng(71)
        for number, side in enumerate((128,85,64,17), 1):
            pixels = rng.integers(0,256,(side,side,3), dtype=np.uint8)
            yield number, "synthetic", Image.fromarray(pixels), None
        return
    images = Path(images)
    if not images.is_dir():
        raise FileNotFoundError("Dataset image directory does not exist")
    paths = sorted(images.rglob("*.png"))
    if len(paths) < count:
        raise ValueError("Dataset directory contains fewer PNG images than requested")
    # spread the sample through the available dataset without copying its directory
    selection = np.random.default_rng(71).choice(len(paths), size=count, replace=False)
    for number, index in enumerate(selection, 1):
        with Image.open(paths[int(index)]) as opened:
            photo = ImageOps.exif_transpose(opened).convert("RGB")
        if photo.width != photo.height or photo.width < 1024:
            raise ValueError("This dataset review expects square images of at least 1024 pixels")
        reference = photo.resize((1024,1024), Image.Resampling.BICUBIC)
        yield number, "upscale_128_to_1024", reference.resize((128,128), Image.Resampling.BICUBIC), reference
        reference = photo.resize((256,256), Image.Resampling.BICUBIC)
        for reduction, side in ((2,128),(3,85),(4,64)):
            yield number, f"restore_{reduction}x_to_256", reference.resize((side,side), Image.Resampling.BICUBIC), reference


def review(source, output, images=None, count=2, core=16, synthetic=False):
    """Save a resumable review record and an image-free report of execution agreement"""
    if count < 1 or core < 1:
        raise ValueError("Sample count and retained region side must be positive")
    if images is None and not synthetic:
        raise ValueError("Supply --images for the FFHQ directory or choose --synthetic")
    if images is not None and synthetic:
        raise ValueError("Choose dataset images or synthetic inputs")
    source, output = Path(source), Path(output)
    metadata = model_description(source)
    if images is not None and not Path(images).is_dir():
        raise FileNotFoundError("Dataset image directory does not exist")
    output.mkdir(parents=True, exist_ok=False)
    print("Separating the existing integer file without retraining or calibration", flush=True)
    manifest = prepare(source, output / "components", core=core)
    full, split = interpreter(source), SplitFace(output / "components")
    report = {"schema": "tinysr.face_split_review.v1", "status": "running",
              "source_sha256": sha256(source), "model_config": metadata["model_config"],
              "execution": "desktop_integer_kernel_comparison",
              "input_kind": "synthetic" if synthetic else "dataset",
              "camera_measured": False, "components": manifest["components"], "cases": []}

    def save():
        # only this allowlisted report enters the public metrics archive
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    save()
    try:
        for number, kind, low, reference in cases(images, count):
            print(f"Sample {number}, {kind}", flush=True)
            result, first, second = compare_case(full, split, low)
            result.update({"sample": number, "test": kind})
            report["cases"].append(result)
            if reference is not None:
                folder = output / "local_only" / f"sample_{number:03d}" / kind
                folder.mkdir(parents=True)
                low.save(folder / "model_input.png")
                reference.save(folder / "reference.png")
                first.save(folder / "original_int8_native.png")
                second.save(folder / "split_int8_native.png")
                original = first.resize(reference.size, Image.Resampling.BICUBIC)
                divided = second.resize(reference.size, Image.Resampling.BICUBIC)
                original.save(folder / "original_int8_comparison.png")
                divided.save(folder / "split_int8_comparison.png")
                sheet([reference, low.resize(reference.size, Image.Resampling.BICUBIC), original, divided],
                      ["Reference", "Bicubic from model input", "Original INT8", "Split INT8"]).save(folder / "comparison.png")
            print(f"  Exact integer agreement: {result['raw_equal']}; maximum difference: {result['raw_max_absolute_error']}", flush=True)
            save()
        report["status"] = "passed" if report["cases"] and all(row["raw_equal"] for row in report["cases"]) else "failed_parity"
    except BaseException:
        report["status"] = "interrupted_or_failed"
        save()
        raise
    save()
    with ZipFile(output / "metrics_only.zip", "w", ZIP_DEFLATED) as archive:
        archive.write(output / "report.json", "report.json")
    print(f"Split review {report['status']}: {output / 'metrics_only.zip'}", flush=True)
    if report["status"] != "passed":
        raise RuntimeError("Split output differs from the original; retain the report before a camera test")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(DEFAULT_MODEL))
    parser.add_argument("--output", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--images", type=Path)
    inputs.add_argument("--synthetic", action="store_true")
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--core", type=int, default=16)
    args = parser.parse_args()
    review(args.model, args.output, args.images, args.count, args.core, args.synthetic)


if __name__ == "__main__":
    main()
