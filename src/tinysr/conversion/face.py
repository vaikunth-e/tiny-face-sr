"""Convert the maintained residual or dense generator to a fixed INT8 correction core"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from tinysr.evaluation.deployment import write_report


def tensorflow_core(config, state, tile):
    """Transfer exact convolution weights and PyTorch PixelShuffle channel ordering"""
    import tensorflow as tf

    channels, blocks, scale = (config[k] for k in ("channels", "blocks", "scale"))
    if config.get("architecture") not in ("residual", "dense") or scale not in (3, 8):
        raise ValueError("Only maintained residual and dense generators are supported")
    state = dict(state)
    step = 2 if config["architecture"] == "residual" else 3
    for index, factor in enumerate([3] if scale == 3 else [2, 2, 2]):
        prefix = f"upsample.{index * step}"
        order = np.arange(channels * factor * factor).reshape(channels, factor, factor)
        order = order.transpose(1, 2, 0).reshape(-1)
        # permute constant filters rather than add a gather over live feature maps
        for suffix in (".weight", ".bias"):
            state[prefix + suffix] = state[prefix + suffix][order]
    weights = {name: tf.constant(value, tf.float32) for name, value in state.items()}

    def conv(value, prefix):
        kernel = tf.transpose(weights[prefix + ".weight"], (2, 3, 1, 0))
        return tf.nn.bias_add(
            tf.nn.conv2d(value, kernel, 1, "SAME"), weights[prefix + ".bias"]
        )

    def dense(value, prefix):
        values = [value]
        for index in range(4):
            values.append(
                tf.nn.leaky_relu(
                    conv(tf.concat(values, 3), prefix + f".layers.{index}"), alpha=0.2
                )
            )
        return value + conv(tf.concat(values, 3), prefix + ".layers.4") * 0.2

    class Core(tf.Module):
        def __init__(self):
            super().__init__()
            self.weights = weights
            self.infer = tf.function(
                self.forward,
                input_signature=[tf.TensorSpec([1, tile, tile, 3], tf.float32)],
                autograph=False,
            )

        def forward(self, low):
            feature = conv(low, "input")
            value = feature
            for index in range(blocks):
                if config["architecture"] == "residual":
                    value = (
                        value
                        + conv(
                            tf.nn.relu(conv(value, f"body.{index}.layers.0")),
                            f"body.{index}.layers.2",
                        )
                        * 0.1
                    )
                else:
                    initial = value
                    for inner in range(3):
                        value = dense(value, f"body.{index}.blocks.{inner}")
                    value = initial + value * 0.2
            value = feature + conv(value, "body_out")
            step = 2 if config["architecture"] == "residual" else 3
            for index, factor in enumerate([3] if scale == 3 else [2, 2, 2]):
                value = tf.nn.depth_to_space(
                    conv(value, f"upsample.{index * step}"), factor
                )
                if step == 3:
                    value = tf.nn.leaky_relu(value, alpha=0.2)
            # bicubic addition stays outside the quantized correction core
            return tf.identity(conv(value, "output"), name="normalized_rgb_correction")

    return Core()


def interpreter(raw):
    """Inspect unfused builtin CPU execution rather than delegated desktop kernels"""
    import tensorflow as tf

    model = tf.lite.Interpreter(
        model_content=raw,
        num_threads=1,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    model.allocate_tensors()
    return model


def invoke(model, value):
    """Apply the file's own affine input and output quantization"""
    from tinysr.conversion.tensorflow import invoke as maintained_invoke

    return maintained_invoke(model, value)[0]


def operator_versions(raw):
    """Read builtin operator versions without assuming firmware kernel compatibility"""
    from tensorflow.lite.python import schema_py_generated as schema

    model = schema.Model.GetRootAsModel(raw, 0)
    names = {
        value: name
        for name, value in vars(schema.BuiltinOperator).items()
        if isinstance(value, int)
    }
    return [
        {
            "operator": names.get(model.OperatorCodes(i).BuiltinCode(), "CUSTOM"),
            "version": model.OperatorCodes(i).Version(),
        }
        for i in range(model.OperatorCodesLength())
    ]


def convert(bridge, output):
    """Reject a changed float function before attempting full integer conversion"""
    import tensorflow as tf
    from tinysr.conversion.tensorflow import audit

    bridge, output = Path(bridge), Path(output)
    metadata = json.loads((bridge / "bridge.json").read_text())
    with np.load(bridge / "bridge.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    calibration = arrays.pop("calibration")
    evaluation = arrays.pop("evaluation")
    reference = arrays.pop("reference")
    core = tensorflow_core(metadata["model_config"], arrays, metadata["tile"])
    errors = []
    for low, expected in zip(evaluation, reference):
        prediction = core.infer(low[None]).numpy()[0]
        errors.append(float(np.max(np.abs(prediction - expected))))
    if not errors or max(errors) > 0.0001:
        raise ValueError(
            f"PyTorch/TensorFlow float parity failed: maximum errors {errors}"
        )
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": "tinysr.face_conversion.v1",
        "model": metadata,
        "float_parity_max_absolute_error": max(errors),
        "quantization": "post_training_full_integer",
        "hardware_verified": False,
        "camera_seconds": None,
        "models": {},
    }
    from tinysr.models.registry import model_records, selected_artifact

    baseline = next(row for row in model_records() if row["id"] == "C16")
    baseline_raw = selected_artifact(baseline, "residual_int8.tflite").read_bytes()
    baseline_runtime = interpreter(baseline_raw)
    baseline_details = audit(baseline_runtime)
    report["existing_c16"] = {
        "bytes": len(baseline_raw),
        "registry_identity_verified": True,
        "input": baseline_details["inputs"],
        "output": baseline_details["outputs"],
        "operators": sorted(set(baseline_details["operators"])),
        "operator_versions": operator_versions(baseline_raw),
        "hardware_run_this_task": False,
    }
    del baseline_runtime
    for kind in ("fp32", "int8"):
        print(
            f"Converting {kind}; this may take several minutes for a large network",
            flush=True,
        )
        converter = tf.lite.TFLiteConverter.from_concrete_functions(
            [core.infer.get_concrete_function()], core
        )
        if kind == "int8":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.representative_dataset = lambda: (
                [value[None].astype(np.float32)] for value in calibration
            )
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.int8
            converter.inference_output_type = tf.int8
        raw = converter.convert()
        (output / (kind + ".tflite")).write_bytes(raw)
        model = interpreter(raw)
        details = audit(model)
        if kind == "int8":
            if any(row["dtype"].startswith("float") for row in details["tensors"]):
                raise ValueError("A floating tensor remains in the integer graph")
            if (
                details["inputs"][0]["dtype"] != "int8"
                or details["outputs"][0]["dtype"] != "int8"
            ):
                raise ValueError("Integer input/output conversion failed")
        rows = []
        for index, (low, expected) in enumerate(zip(evaluation, reference), 1):
            predicted = invoke(model, low[None])[0]
            private = output / "local_only" / f"sample_{index:03}"
            private.mkdir(parents=True, exist_ok=True)
            input_image = Image.fromarray(
                np.clip(np.rint(low * 255), 0, 255).astype(np.uint8)
            )
            bicubic = input_image.resize(
                (expected.shape[1], expected.shape[0]), Image.Resampling.BICUBIC
            )
            base = np.asarray(bicubic, np.float32)
            for name, residual in (("torch", expected), (kind, predicted)):
                Image.fromarray(
                    np.clip(np.floor(base + residual * 255 + 0.5), 0, 255).astype(
                        np.uint8
                    )
                ).save(private / (name + ".png"))
            input_image.save(private / "input.png")
            bicubic.save(private / "bicubic.png")
            delta = np.abs(predicted - expected)
            rows.append(
                {
                    "correction_mae_rgb_levels": float(delta.mean() * 255),
                    "correction_max_error_rgb_levels": float(delta.max() * 255),
                }
            )
        report["models"][kind] = {
            "bytes": len(raw),
            "operators": sorted(set(details["operators"])),
            "operator_versions": operator_versions(raw),
            "input": details["inputs"],
            "output": details["outputs"],
            "held_out_parity": rows,
            "strict_no_float_tensors": kind == "int8",
            "camera_operator_versions_verified": False,
        }
        if (
            kind == "fp32"
            and max(row["correction_max_error_rgb_levels"] for row in rows) > 0.0255
        ):
            write_report(output, report)
            raise ValueError(
                "TFLite FP32 parity failed; INT8 conversion was not attempted"
            )
        write_report(output, report)
        del model
    for index in range(1, len(evaluation) + 1):
        private = output / "local_only" / f"sample_{index:03}"
        side = max(256, metadata["tile"] * metadata["model_config"]["scale"])
        sheet = Image.new("RGB", (side * 2, (side + 32) * 2), "white")
        draw = ImageDraw.Draw(sheet)
        for n, (name, label) in enumerate(
            (
                ("torch", "PyTorch FP32 reference"),
                ("fp32", "TFLite FP32 export"),
                ("int8", "TFLite INT8 export"),
                ("bicubic", "Bicubic only"),
            )
        ):
            x, y = n % 2 * side, n // 2 * (side + 32)
            draw.text((x + 4, y + 4), label, fill="black")
            with Image.open(private / (name + ".png")) as image:
                sheet.paste(
                    image.resize((side, side), Image.Resampling.NEAREST), (x, y + 32)
                )
        sheet.save(private / "comparison.png")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    convert(args.bridge, args.output)


if __name__ == "__main__":
    main()
