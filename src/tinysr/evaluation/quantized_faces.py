"""Review whole FFHQ faces with unchanged PyTorch and resized TFLite generators"""

import argparse
from contextlib import contextmanager
import gc
import json
from pathlib import Path
import threading
import time
import zipfile

import numpy as np
from PIL import Image, ImageDraw

from tinysr.common.io import sha256
from tinysr.evaluation.photo_review import load_photo, scores
from tinysr.evaluation.deployment import write_report


@contextmanager
def progress(label):
    """Print a stage and periodic elapsed time while native inference runs"""
    begin = time.monotonic()
    done = threading.Event()

    def heartbeat():
        while not done.wait(15):
            print(
                f"{label}: still running ({time.monotonic() - begin:.0f}s)", flush=True
            )

    print(label, flush=True)
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()
        print(f"{label}: ended after {time.monotonic() - begin:.1f}s", flush=True)


def render(low, correction, scale):
    """Reuse maintained bicubic addition, clipping and RGB rounding"""
    from tinysr.models.face_inference import reconstruct

    def predict(_):
        return correction

    predict.scale = scale
    return reconstruct(low, predict)


def prepare(
    checkpoint, images, conversion, output, count=2, device="auto", input_side=128
):
    """Reconstruct held-out source membership and predict complete faces with PyTorch"""
    import torch
    from tinysr.models.face_inference import load_predictor

    conversion, output = Path(conversion), Path(output)
    metadata = json.loads((conversion / "bridge/bridge.json").read_text())
    if not 1 <= count <= metadata["evaluation_count"] or input_side not in (
        32,
        64,
        128,
    ):
        raise ValueError(
            "Choose one through the saved evaluation count, and input side 32, 64 or 128"
        )
    if metadata["model_config"].get("scale") != 8:
        raise ValueError(
            "This complete-face review currently requires the maintained 8x generator"
        )
    exports = {
        kind: conversion / "export" / (kind + ".tflite") for kind in ("fp32", "int8")
    }
    # prove that both renderers use the weights from this exact conversion bridge
    with progress("Checking checkpoint against the existing conversion weights"):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        for field in ("model_config", "epoch", "step", "objective", "weight_selection"):
            if saved.get(field) != metadata.get(field):
                raise ValueError(
                    f"Checkpoint differs from conversion metadata: {field}"
                )
        with np.load(conversion / "bridge/bridge.npz", allow_pickle=False) as bridge:
            names = set(bridge.files) - {"calibration", "evaluation", "reference"}
            if names != set(saved["model_state"]):
                raise ValueError("Conversion weight names differ from the checkpoint")
            for name in names:
                if not np.array_equal(bridge[name], saved["model_state"][name].numpy()):
                    raise ValueError(
                        "Conversion weights differ from the selected checkpoint"
                    )
            old_inputs = bridge["evaluation"][:count].copy()
        hashes = {kind: sha256(path) for kind, path in exports.items()}
        del saved
    with progress("Listing the original FFHQ directory"):
        paths = sorted(
            p
            for p in Path(images).rglob("*")
            if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
    total = metadata["calibration_count"] + metadata["evaluation_count"]
    if len(paths) < total:
        raise ValueError(
            "The FFHQ directory does not contain the original calibration selection"
        )
    indices = np.linspace(0, len(paths) - 1, total, dtype=int)
    selected = []
    with progress(
        "Checking complete FFHQ images against the held-out calibration patches"
    ):
        for number in range(count):
            k = metadata["calibration_count"] + number
            path = paths[indices[k]]
            if not path.stem.isdecimal() or not 0 <= int(path.stem) < 70000:
                raise ValueError("Select the original numbered FFHQ dataset directory")
            original = load_photo(path)
            if original.size != (1024, 1024):
                raise ValueError("The original FFHQ images must be 1024x1024")
            canonical = (
                np.asarray(
                    original.resize((128, 128), Image.Resampling.BICUBIC), np.float32
                )
                / 255
            )
            tile = metadata["tile"]
            x, y = 37 * k % (129 - tile), 53 * k % (129 - tile)
            if not np.array_equal(
                canonical[y : y + tile, x : x + tile], old_inputs[number]
            ):
                raise ValueError(
                    "Source images no longer reproduce the saved held-out patches; select the original directory"
                )
            selected.append((int(path.stem), original))
    output.mkdir(parents=True, exist_ok=False)
    # compare full float precision rather than CUDA's faster TF32 convolution mode
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with progress("Loading the original PyTorch model"):
        predict, identity = load_predictor(checkpoint, device)
    rows = []
    for number, (image_id, original) in enumerate(selected, 1):
        name = f"sample_{number:03}"
        folder = output / "local_only" / name
        folder.mkdir(parents=True)
        low = original.resize((input_side, input_side), Image.Resampling.BICUBIC)
        side = input_side * 8
        reference = (
            original
            if side == 1024
            else original.resize((side, side), Image.Resampling.BICUBIC)
        )
        original.save(folder / "original.png")
        reference.save(folder / "reference.png")
        low.save(folder / "input.png")
        bicubic = low.resize((side, side), Image.Resampling.BICUBIC)
        bicubic.save(folder / "bicubic.png")
        begin = time.monotonic()
        with progress(f"{name}: PyTorch whole-face {input_side} -> {side}"):
            correction = predict(low)
        np.save(folder / "torch_correction.npy", correction, allow_pickle=False)
        picture = render(low, correction, 8)
        picture.save(folder / "torch.png")
        rows.append(
            {
                "sample": name,
                "ffhq_id": image_id,
                "input_side": input_side,
                "output_side": side,
                "source_side": 1024,
                "pytorch_seconds": time.monotonic() - begin,
                "pytorch_vs_reference": scores(picture, reference),
                "bicubic_vs_reference": scores(bicubic, reference),
            }
        )
    manifest = {
        "schema": "tinysr.quantized_face_inputs.v1",
        "model": {
            k: metadata[k]
            for k in ("model_config", "epoch", "step", "objective", "weight_selection")
        },
        "export_sha256": hashes,
        "checkpoint_sha256": identity["checkpoint_sha256"],
        "sample_count": count,
        "samples": rows,
        "input_side": input_side,
        "calibration_reused_without_refitting": True,
        "held_out_membership_verified": True,
    }
    (output / "inputs.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Prepared {count} complete faces; TensorFlow review is next", flush=True)
    return manifest


def resize_runtime(runtime, side, scale=8):
    """Resize the fully convolutional graph and verify its propagated output geometry"""
    inp = runtime.get_input_details()[0]
    runtime.resize_tensor_input(inp["index"], [1, side, side, 3], strict=False)
    runtime.allocate_tensors()
    actual = runtime.get_output_details()[0]["shape"].tolist()
    if actual != [1, side * scale, side * scale, 3]:
        raise ValueError(f"Resized graph has unexpected output shape: {actual}")
    return runtime


def sheet(folder, input_side):
    """Show complete faces with explicit native dimensions and retain native PNGs"""
    items = [
        ("original", "Original FFHQ: 1024 x 1024"),
        ("input", f"Model input: {input_side} x {input_side} (enlarged)"),
        ("bicubic", f"Bicubic: {input_side * 8} x {input_side * 8}"),
        ("torch", "PyTorch FP32"),
        ("fp32", "TFLite FP32"),
        ("int8", "TFLite INT8"),
    ]
    panel, heading = 512, 40
    image = Image.new("RGB", (panel * 3, (panel + heading) * 2), "white")
    draw = ImageDraw.Draw(image)
    for index, (name, label) in enumerate(items):
        x, y = index % 3 * panel, index // 3 * (panel + heading)
        draw.text((x + 5, y + 7), label, fill="black")
        with Image.open(folder / (name + ".png")) as opened:
            method = (
                Image.Resampling.NEAREST
                if name == "input"
                else Image.Resampling.LANCZOS
            )
            image.paste(opened.resize((panel, panel), method), (x, y + heading))
    image.save(folder / "comparison.png")


def review(conversion, output, threads=2):
    """Validate old tile results, then run the same exports on complete faces"""
    from tinysr.conversion.face import invoke
    from tinysr.conversion.tensorflow import audit
    import tensorflow as tf

    conversion, output = Path(conversion), Path(output)
    manifest = json.loads((output / "inputs.json").read_text())
    old_report = json.loads((conversion / "export/report.json").read_text())
    with np.load(conversion / "bridge/bridge.npz", allow_pickle=False) as archive:
        old_input, old_reference = archive["evaluation"][0], archive["reference"][0]
    rows = [{**row, "results": {}} for row in manifest["samples"]]
    report = {
        "schema": "tinysr.quantized_face_review.v1",
        "status": "partial",
        "model": manifest["model"],
        "input_side": manifest["input_side"],
        "whole_face_execution": True,
        "calibration_reused_without_refitting": True,
        "held_out_membership_verified": True,
        "execution": "desktop",
        "hardware_verified": False,
        "samples": rows,
    }
    write_report(output, report)
    for kind in ("fp32", "int8"):
        path = conversion / "export" / (kind + ".tflite")
        if sha256(path) != manifest["export_sha256"][kind]:
            raise ValueError("An exported model changed after preparation")
        with progress(
            f"{kind}: loading the existing exported model and checking its original tile"
        ):
            runtime = tf.lite.Interpreter(
                model_path=str(path),
                num_threads=threads,
                experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
            )
            runtime.allocate_tensors()
            details = audit(runtime)
            if kind == "int8" and (
                any(t["dtype"].startswith("float") for t in details["tensors"])
                or details["inputs"][0]["dtype"] != "int8"
                or details["outputs"][0]["dtype"] != "int8"
            ):
                raise ValueError("The reused model is not a full integer export")
            old_output = invoke(runtime, old_input[None])[0]
            error = float(np.abs(old_output - old_reference).mean() * 255)
            recorded = old_report["models"][kind]["held_out_parity"][0][
                "correction_mae_rgb_levels"
            ]
            if not np.isclose(error, recorded, rtol=0.02, atol=0.0001):
                raise ValueError(
                    "The original tile result does not match the saved conversion report"
                )
        with progress(
            f'{kind}: allocating whole-face tensors at input side {manifest["input_side"]}'
        ):
            resize_runtime(runtime, manifest["input_side"])
        for row in rows:
            folder = output / "local_only" / row["sample"]
            low = load_photo(folder / "input.png")
            expected = np.load(folder / "torch_correction.npy", allow_pickle=False)
            begin = time.monotonic()
            with progress(f'{row["sample"]}: {kind} whole-face inference'):
                correction = invoke(runtime, np.asarray(low, np.float32)[None] / 255)[0]
            delta = np.abs(correction - expected)
            result = {
                "seconds": time.monotonic() - begin,
                "correction_mae_rgb_levels": float(delta.mean() * 255),
                "correction_max_error_rgb_levels": float(delta.max() * 255),
            }
            row["results"][kind] = result
            write_report(output, report)
            if kind == "fp32" and result["correction_max_error_rgb_levels"] > 0.0255:
                raise ValueError(
                    "Resized FP32 graph does not match PyTorch; INT8 face review was stopped"
                )
            picture = render(low, correction, 8)
            picture.save(folder / (kind + ".png"))
            result["reconstruction_vs_reference"] = scores(
                picture, load_photo(folder / "reference.png")
            )
        del runtime
        gc.collect()
    for row in rows:
        sheet(output / "local_only" / row["sample"], manifest["input_side"])
    report["status"] = "complete"
    write_report(output, report)
    # share only explicitly selected FFHQ image products and the anonymous report
    with zipfile.ZipFile(
        output / "dataset_review.zip", "w", zipfile.ZIP_DEFLATED
    ) as archive:
        archive.writestr("report.json", json.dumps(report, indent=2))
        for row in rows:
            for name in (
                "original",
                "reference",
                "input",
                "bicubic",
                "torch",
                "fp32",
                "int8",
                "comparison",
            ):
                path = output / "local_only" / row["sample"] / (name + ".png")
                archive.write(path, row["sample"] + "/" + path.name)
    print(f"Complete: {output.resolve()}", flush=True)
    print(
        "Share dataset_review.zip for dataset images, or metrics_only.zip for numbers only",
        flush=True,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--count", type=int, default=2)
    p.add_argument("--device", default="auto")
    p.add_argument("--input-side", type=int, default=128)
    p = commands.add_parser("review")
    p.add_argument("--threads", type=int, default=2)
    for p in commands.choices.values():
        p.add_argument("--conversion", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    globals()[command](**args)


if __name__ == "__main__":
    main()
