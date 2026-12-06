"""Measure deployment costs and prepare fixed-tile conversion without training"""

import argparse
import json
import math
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image, ImageOps


def write_report(output, report):
    """Write only explicitly constructed numeric and technical report fields"""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=2, allow_nan=False)
    (output / "report.json").write_text(text, encoding="utf-8")
    with zipfile.ZipFile(
        output / "metrics_only.zip", "w", zipfile.ZIP_DEFLATED
    ) as archive:
        archive.writestr("report.json", text)


def model_cost(config, side):
    """Trace tensor shapes on the meta device without allocating image-sized arrays"""
    import torch
    from tinysr.models.generative import generator
    from tinysr.models.residual import TinySR

    if side < 2:
        raise ValueError("Input side must be at least two pixels")
    cfg = dict(config)
    baseline = cfg.get("variant") == "residual"
    with torch.device("meta"):
        model = TinySR(**cfg) if baseline else generator(cfg)
        low = torch.empty(1, 3, side, side)
        base = torch.empty(1, 3, side * cfg["scale"], side * cfg["scale"])
    rows = []
    handles = []
    for name, layer in model.named_modules():
        if isinstance(layer, torch.nn.Conv2d):

            def record(module, inputs, output, name=name):
                # these are unfused graph tensors, not a measured runtime arena
                elements = math.prod(output.shape)
                macs = (
                    elements
                    * module.in_channels
                    // module.groups
                    * math.prod(module.kernel_size)
                )
                rows.append(
                    {
                        "layer": name,
                        "output_nchw": list(output.shape),
                        "int8_output_bytes": elements,
                        "convolution_macs": macs,
                    }
                )

            handles.append(layer.register_forward_hook(record))
    try:
        model(low, base)
    finally:
        for handle in handles:
            handle.remove()
    parameters = sum(p.numel() for p in model.parameters())
    # each same-padded 3x3 convolution adds one pixel of context at its own scale
    if baseline:
        margin = cfg["blocks"] + 1
    else:
        depth = (
            2 * cfg["blocks"]
            if cfg["architecture"] == "residual"
            else 15 * cfg["blocks"]
        )
        margin = depth + 2
        resolution = 1
        for factor in ([3] if cfg["scale"] == 3 else [2, 2, 2]):
            margin += 1 / resolution
            resolution *= factor
        margin = math.ceil(margin + 1 / resolution)
    return {
        "model_config": cfg,
        "input_side": side,
        "output_side": side * cfg["scale"],
        "parameters": parameters,
        "fp32_parameter_bytes": 4 * parameters,
        "int8_parameter_bytes_approx": parameters,
        "convolution_macs": sum(r["convolution_macs"] for r in rows),
        "largest_unfused_int8_conv_output_bytes": max(
            r["int8_output_bytes"] for r in rows
        ),
        "conservative_context_margin_input_pixels": margin,
        "tile_interior_side_after_context": max(0, side - 2 * margin),
        "firmware_459_float_output_copy_bytes": 4 * 3 * (side * cfg["scale"]) ** 2,
        "layers": rows,
        "execution": "derived_from_source_shapes_not_camera_measurement",
        "arena_bytes": None,
        "camera_seconds": None,
    }


def profile(output):
    """Compare maintained architectures without requiring unavailable trained weights"""
    configs = [
        {"variant": "residual", "channels": 16, "blocks": 2, "scale": 4},
        {
            "architecture": "residual",
            "channels": 128,
            "blocks": 32,
            "scale": 8,
            "input_size": 128,
        },
        {
            "architecture": "dense",
            "channels": 64,
            "blocks": 23,
            "scale": 3,
            "input_size": 128,
        },
    ]
    records = [
        model_cost(cfg, side)
        for cfg in configs
        for side in ((64,) if "variant" in cfg else (16, 32, 64, 128))
    ]
    report = {
        "schema": "tinysr.deployment_cost.v1",
        "models": records,
        "notes": [
            "INT8 parameter bytes exclude bias precision, scales and file overhead",
            "Largest unfused tensor is not total peak memory or a TFLite arena estimate",
            "MACs exclude pixel shuffle, additions, activations, interpolation and USB",
            "Small tiles are benchmarks, not proof of faithful full-face reconstruction",
        ],
    }
    write_report(output, report)
    for row in records:
        cfg = row["model_config"]
        print(
            f"{cfg.get('architecture', 'C16')} {row['input_side']} -> {row['output_side']}: "
            f"{row['parameters']:,} parameters, {row['convolution_macs']:,} MACs, "
            f"largest unfused INT8 tensor {row['largest_unfused_int8_conv_output_bytes']:,} bytes",
            flush=True,
        )
    return report


def prepare(checkpoint, images, output, tile=16, count=48):
    """Export validated weights and disjoint real-image calibration and parity inputs"""
    import torch
    from tinysr.models.generative import generator

    if tile < 8 or tile > 64 or count < 12:
        raise ValueError("Use tile 8 through 64 and at least twelve real images")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = saved["model_config"]
    if cfg.get("input_size") != 128 or saved.get("weight_selection") != "ema":
        raise ValueError("Use the trained nominal-128 EMA inference checkpoint")
    model = generator(cfg).eval()
    model.load_state_dict(saved["model_state"], strict=True)
    image_paths = sorted(
        p
        for p in Path(images).rglob("*")
        if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if len(image_paths) < count:
        raise ValueError(f"Need at least {count} images in the selected FFHQ directory")
    # spread selection through the directory instead of copying an entire dataset
    indices = np.linspace(0, len(image_paths) - 1, count, dtype=int)
    values = []
    for index in indices:
        with Image.open(image_paths[index]) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
            if image.width != image.height:
                raise ValueError("Calibration expects square aligned FFHQ photographs")
            canonical = (
                np.asarray(
                    image.resize((128, 128), Image.Resampling.BICUBIC), dtype=np.float32
                )
                / 255
            )
            # deterministic patch locations cover different face regions at the trained scale
            k = len(values)
            x, y = (37 * k) % (129 - tile), (53 * k) % (129 - tile)
            values.append(canonical[y : y + tile, x : x + tile].copy())
    arrays = np.stack(values)
    split = count - max(4, count // 6)
    references = []
    with torch.inference_mode():
        for value in arrays[split:]:
            low = torch.from_numpy(value.transpose(2, 0, 1).copy())[None]
            base = torch.zeros(1, 3, tile * cfg["scale"], tile * cfg["scale"])
            references.append(model(low, base)[0].permute(1, 2, 0).numpy())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    np.savez(
        output / "bridge.npz",
        **{k: v.cpu().numpy() for k, v in saved["model_state"].items()},
        calibration=arrays[:split],
        evaluation=arrays[split:],
        reference=np.stack(references),
    )
    metadata = {
        "schema": "tinysr.deployment_bridge.v1",
        "model_config": cfg,
        "tile": tile,
        "epoch": saved.get("epoch"),
        "step": saved.get("step"),
        "objective": saved.get("objective"),
        "weight_selection": "ema",
        "calibration_count": split,
        "evaluation_count": count - split,
        "semantics": "normalized_rgb_correction_added_to_external_bicubic",
        "cost": model_cost(cfg, tile),
    }
    (output / "bridge.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(
        f"Prepared {split} calibration patches and {count - split} held-out conversion checks",
        flush=True,
    )
    return metadata


def camera(
    output,
    port=None,
    model="/TinyFaceSR/models/c16-4x.tflite",
    timeout=180,
    local_model=None,
):
    """Run a temporary synthetic-input benchmark without changing camera files"""
    import time
    import secrets
    from tinysr.camera.usbdbg import OpenMV
    from tinysr.camera.viewer import discover_ports
    from importlib.resources import files

    if port is None:
        _, candidates = discover_ports()
        if len(candidates) != 1:
            raise ValueError(
                f"Expected one OpenMV camera; recognized {len(candidates)}"
            )
        port = next(iter(candidates))
    from tinysr.common.io import sha256

    if local_model is None:
        if model != "/TinyFaceSR/models/c16-4x.tflite":
            raise ValueError(
                "Supply --local-model to verify the exact converted camera file"
            )
        from tinysr.models.registry import model_records, selected_artifact

        record = next(row for row in model_records() if row["id"] == "C16")
        local_model = selected_artifact(record, "residual_int8.tflite")
    expected = sha256(local_model)
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=False)
    script = (
        files("tinysr.device.openmv")
        .joinpath("deployment_probe.py")
        .read_text(encoding="utf-8")
    )
    run_id = secrets.token_hex(8)
    script = script.replace("__RUN_ID__", repr(run_id))
    script = script.replace("__MODEL_PATH__", repr(model)).replace(
        "__EXPECTED_HASH__", repr(expected)
    )
    captured = ""
    report = None
    print("Close the viewer first; this temporarily stops the resident app", flush=True)
    try:
        with OpenMV(port) as device:
            device.stop()
            device.execute(script)
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                text = device.text()
                if text:
                    captured += text
                    print(text, end="", flush=True)
                    for line in captured.splitlines():
                        if line.startswith("TINYSR_DEPLOY_REPORT|"):
                            try:
                                candidate = json.loads(line.split("|", 1)[1])
                                if candidate.get("run_id") == run_id:
                                    report = candidate
                            except json.JSONDecodeError:
                                continue
                    if report is not None:
                        break
                else:
                    time.sleep(0.05)
            if report is None:
                raise TimeoutError(
                    "No complete camera report; see the retained local console"
                )
    finally:
        (destination / "console_local.txt").write_text(captured, encoding="utf-8")
        print("Unplug and reconnect the camera to restart the resident app", flush=True)
    # the device constructs this report without image pixels, paths or free-form errors
    report.pop("run_id", None)
    write_report(destination, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("profile")
    p.add_argument("--output", type=Path, required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--images", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tile", type=int, default=16)
    p.add_argument("--count", type=int, default=48)
    p = commands.add_parser("camera")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--port")
    p.add_argument("--model", default="/TinyFaceSR/models/c16-4x.tflite")
    p.add_argument("--timeout", type=float, default=180)
    p.add_argument("--local-model", type=Path)
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "prepare" and args["images"] is None:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        try:
            selected = filedialog.askdirectory(
                title="Choose the directory containing aligned FFHQ PNGs"
            )
        finally:
            root.destroy()
        if not selected:
            raise SystemExit("Cancelled before preparing conversion data")
        args["images"] = Path(selected)
    report = globals()[command](**args)
    if report.get("status") == "failed":
        raise SystemExit("Camera test failed; retain the report and local console")


if __name__ == "__main__":
    main()
