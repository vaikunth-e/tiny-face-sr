"""Export ordinary/PTQ and trained-QAT arms with explicit numerical gates"""

import argparse
import json
from pathlib import Path

import numpy as np

from tinysr.common.io import sha256, write_json
from tinysr.conversion.face import (
    interpreter,
    invoke,
    operator_versions,
    tensorflow_core,
)
from tinysr.conversion.tensorflow import audit
from tinysr.models.quality_core import tensorflow_qat_core


def prepare(study, arm, output, tile=16, step=None):
    """Use training-only calibration and disjoint validation inputs for parity witnesses"""
    import torch

    from tinysr.models.quality_quantization import QuantizedStudent
    from tinysr.training.quality_study import datasets, load_model, read_study

    study, output = Path(study), Path(output)
    cfg = read_study(study)
    if tile < 4 or tile > 128 or output.exists():
        raise ValueError("Use a fresh bridge output and a tile from 4 through 128")
    checkpoint = (
        study / "runs" / arm / (f"milestones/step_{step:09}.pt" if step else "best.pt")
        if arm != "frozen"
        else Path(cfg["student"]["path"])
    )
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if arm != "frozen":
        state = torch.load(
            study / "runs" / arm / "last.pt", map_location="cpu", weights_only=True
        )["state"]
        if state["status"] not in ("complete", "plateau", "paused"):
            raise ValueError("Pause the writer or wait for completion before exporting")
        if step is not None and saved["step"] != step:
            raise ValueError("The requested matched checkpoint has the wrong update")
    model, config = load_model(checkpoint, "cpu")
    training, validation = datasets(cfg)

    def patches(dataset, count):
        result = []
        for index in range(min(count, len(dataset))):
            low = dataset[index, 0, "direct"][0]
            top = (index * 13) % (low.shape[-2] - tile + 1)
            left = (index * 7) % (low.shape[-1] - tile + 1)
            result.append(
                low[:, top : top + tile, left : left + tile].permute(1, 2, 0).numpy()
            )
        return np.stack(result)

    calibration, evaluation = patches(training, 40), patches(validation, 8)
    active = model
    ranges = saved.get("qat_ranges")
    if "qat" in arm and ranges is None:
        raise ValueError("QAT export requires the trained range state")
    if ranges:
        active = QuantizedStudent(model, config)
        for name, record in ranges.items():
            active.ranges[name].lower.copy_(torch.tensor(record["lower"]))
            active.ranges[name].upper.copy_(torch.tensor(record["upper"]))
        active.configure(observe=False)
    tensors = torch.from_numpy(evaluation.transpose(0, 3, 1, 2))
    with torch.no_grad():
        base = torch.zeros(
            len(tensors), 3, tile * config["scale"], tile * config["scale"]
        )
        reference = active(tensors, base).permute(0, 2, 3, 1).numpy()
    output.mkdir(parents=True)
    arrays = {name: value.cpu().numpy() for name, value in model.state_dict().items()}
    np.savez(
        output / "bridge.npz",
        **arrays,
        calibration=calibration,
        evaluation=evaluation,
        reference=reference,
    )
    write_json(
        output / "bridge.json",
        {
            "schema": "tinysr.quality_bridge.v1",
            "arm": arm,
            "checkpoint_sha256": sha256(checkpoint),
            "training_step": saved.get("step"),
            "selection": "matched_update" if step else "best_eligible_lpips",
            "model_config": config,
            "tile": tile,
            "qat_ranges": ranges,
            "calibration_split": "train",
            "evaluation_split": "val",
        },
    )


def convert(bridge, output):
    """Preserve QAT annotations, require full INT8 tensors and audit actual exported error"""
    import tensorflow as tf

    bridge, output = Path(bridge), Path(output)
    if output.exists():
        raise FileExistsError("Use a fresh conversion output")
    metadata = json.loads((bridge / "bridge.json").read_text())
    with np.load(bridge / "bridge.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    calibration, evaluation, expected = [
        arrays.pop(k) for k in ("calibration", "evaluation", "reference")
    ]
    ranges = metadata["qat_ranges"]
    core = (
        tensorflow_qat_core(metadata["model_config"], arrays, ranges, metadata["tile"])
        if ranges
        else tensorflow_core(metadata["model_config"], arrays, metadata["tile"])
    )
    actual = np.stack([core.infer(x[None]).numpy()[0] for x in evaluation])
    parity = float(np.abs(actual - expected).max())
    if parity > 0.0001:
        raise ValueError(f"Training-to-TensorFlow parity failed: {parity}")
    output.mkdir(parents=True)
    converter = tf.lite.TFLiteConverter.from_concrete_functions(
        [core.infer.get_concrete_function()], core
    )
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    # representative inputs cover any remaining unannotated arithmetic, including biases
    converter.representative_dataset = lambda: (
        [x[None].astype(np.float32)] for x in calibration
    )
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    raw = converter.convert()
    (output / "int8.tflite").write_bytes(raw)
    model = interpreter(raw)
    details = audit(model)
    if any(row["dtype"].startswith("float") for row in details["tensors"]):
        raise ValueError("Floating tensors remain in the integer export")
    if any(row["dtype"] != "int8" for row in details["inputs"] + details["outputs"]):
        raise ValueError("Expected signed INT8 input and output")
    if ranges:
        for name, detail in (
            ("low", details["inputs"][0]),
            ("output", details["outputs"][0]),
        ):
            record = ranges[name]
            scale = (record["upper"] - record["lower"]) / 255
            zero = int(np.clip(np.floor(-record["lower"] / scale + 0.5), 0, 255)) - 128
            if (
                not np.isclose(detail["scale"], scale, rtol=1e-5, atol=1e-9)
                or detail["zero_point"] != zero
            ):
                raise ValueError(
                    "The converter changed a trained boundary quantization range"
                )
    errors = []
    for low, reference in zip(evaluation, expected):
        prediction = invoke(model, low[None])[0]
        delta = np.abs(prediction - reference) * 255
        errors.append(
            {
                "correction_mae_rgb_levels": float(delta.mean()),
                "correction_max_rgb_levels": float(delta.max()),
            }
        )
    # the existing viewer reads this description beside the exported integer file
    write_json(
        output / "int8.json",
        {
            "schema": "tinysr.face_lite.v1",
            "semantics": "normalized_rgb_correction_added_to_external_bicubic",
            "model_config": metadata["model_config"],
            "model_sha256": sha256(output / "int8.tflite"),
            "checkpoint_sha256": metadata.get("checkpoint_sha256"),
            "step": metadata.get("training_step"),
            "quantization": "qat" if ranges else "post_training",
        },
    )
    report = {
        "schema": "tinysr.quality_export.v1",
        "arm": metadata["arm"],
        "training_step": metadata.get("training_step"),
        "selection": metadata.get("selection"),
        "quantization": "trained_fake_quant_ranges" if ranges else "post_training",
        "training_to_tensorflow_max_error": parity,
        "model_bytes": len(raw),
        "input": details["inputs"],
        "output": details["outputs"],
        "operators": operator_versions(raw),
        "validation_patch_errors": errors,
        "strict_int8": True,
        "physical_camera_verified": False,
        "complete_face_quality_established": False,
        "integer_kernel_bit_equivalence_claimed": False,
    }
    # numerical error is reported, never relabeled as a perceptual quality pass
    write_json(output / "report.json", report)
    import zipfile

    with zipfile.ZipFile(
        output / "metrics_only.zip", "w", zipfile.ZIP_DEFLATED
    ) as archive:
        archive.writestr("metrics.json", json.dumps(report, indent=2, allow_nan=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--study", type=Path, required=True)
    p.add_argument(
        "--arm",
        choices=("frozen", "ordinary", "qat", "distill", "distill_qat"),
        required=True,
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tile", type=int, default=16)
    p.add_argument(
        "--step", type=int, help="export an equal-update milestone instead of best"
    )
    p = sub.add_parser("convert")
    p.add_argument("--bridge", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    {"prepare": prepare, "convert": convert}[args.pop("action")](**args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
