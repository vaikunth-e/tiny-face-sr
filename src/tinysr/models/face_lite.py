"""Run exported INT8 FaceSR corrections through the desktop comparison API"""

import json
from pathlib import Path

import numpy as np

from tinysr.common.io import sha256
from tinysr.models.runtime import interpreter

SCHEMA = "tinysr.face_lite.v1"
SEMANTICS = "normalized_rgb_correction_added_to_external_bicubic"


def model_description(path):
    """Bind the correction format and architecture to these exact exported bytes"""
    path = Path(path)
    description = path.with_suffix(".json")
    try:
        metadata = json.loads(description.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError(
            f"Missing {description.name}; install the export and its model description together"
        ) from error
    if metadata.get("schema") != SCHEMA or metadata.get("semantics") != SEMANTICS:
        raise ValueError("Unsupported FaceSR export description")
    config = metadata["model_config"]
    if (config.get("architecture") not in ("residual", "dense")
            or config.get("scale") not in (3, 8) or config.get("input_size") != 128):
        raise ValueError("Expected an exported nominal-128 FaceSR model at 3x or 8x")
    if metadata.get("model_sha256") != sha256(path):
        raise ValueError("INT8 model differs from its saved description")
    return metadata


class LiteFace:
    """Resize integer tensors to the selected photo crop and return its RGB correction"""

    def __init__(self, path):
        self.metadata = model_description(path)
        self.scale = self.metadata["model_config"]["scale"]
        try:
            self.runtime = interpreter(path, threads=2)
        except ImportError as error:
            raise RuntimeError(
                'INT8 desktop inference needs a runtime; install with python -m pip install "ai-edge-litert==2.4.1"'
            ) from error
        if any(np.issubdtype(row["dtype"], np.floating) for row in self.runtime.get_tensor_details()):
            raise ValueError("Expected a fully integer FaceSR export")
        self.details()

    def details(self):
        """Check geometry and affine quantization after each tensor allocation"""
        inputs, outputs = self.runtime.get_input_details(), self.runtime.get_output_details()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("Expected one RGB input and one RGB correction output")
        inp, out = inputs[0], outputs[0]
        for detail in (inp, out):
            shape = tuple(detail["shape"])
            if len(shape) != 4 or shape[0] != 1 or shape[3] != 3 or min(shape[1:3]) < 1:
                raise ValueError("Expected positive NHWC RGB tensors with batch size one")
            if detail["dtype"] != np.int8:
                raise ValueError("Expected signed INT8 input and output")
            scale, zero = detail["quantization"]
            if not np.isfinite(scale) or scale <= 0 or not -128 <= zero <= 127:
                raise ValueError("Invalid input or output quantization parameters")
        expected = (1, inp["shape"][1] * self.scale, inp["shape"][2] * self.scale, 3)
        if tuple(out["shape"]) != expected:
            raise ValueError("Model output geometry differs from its saved scale")
        return inp, out

    def __call__(self, photo):
        """Quantize normalized RGB, invoke the network, and dequantize its correction"""
        rgb = np.asarray(photo.convert("RGB"), dtype=np.float32)[None] / 255
        inp, out = self.details()
        if tuple(inp["shape"]) != rgb.shape:
            self.runtime.resize_tensor_input(inp["index"], list(rgb.shape), strict=False)
            self.runtime.allocate_tensors()
            inp, out = self.details()
        scale, zero = inp["quantization"]
        encoded = np.clip(np.rint(rgb / scale + zero), -128, 127).astype(np.int8)
        self.runtime.set_tensor(inp["index"], encoded)
        self.runtime.invoke()
        raw = self.runtime.get_tensor(out["index"])[0].astype(np.float32)
        scale, zero = out["quantization"]
        # the shared renderer adds this normalized correction to external bicubic RGB
        return (raw - zero) * scale


def load_predictor(path):
    """Return the same callable and identity fields used by the PyTorch photo reviews"""
    predict = LiteFace(path)
    saved = predict.metadata
    config = saved["model_config"]
    identity = {
        "backend": "tflite_int8", "scale": predict.scale,
        "architecture": config["architecture"], "channels": config["channels"],
        "blocks": config["blocks"], "checkpoint_epoch": saved.get("epoch"),
        "model_sha256": saved["model_sha256"],
        "runtime_module": type(predict.runtime).__module__,
        "threads": 2,
    }
    return predict, identity
