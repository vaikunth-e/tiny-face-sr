"""Run full-image features once and enlarge overlapping integer regions"""

import json
from pathlib import Path

import numpy as np

from tinysr.common.io import sha256
from tinysr.conversion.face_split import SCHEMA
from tinysr.models.runtime import interpreter


def resize(runtime, shape):
    """Allocate only when a component's input dimensions change"""
    detail = runtime.get_input_details()[0]
    if list(detail["shape"]) != list(shape):
        runtime.resize_tensor_input(detail["index"], list(shape), strict=False)
        runtime.allocate_tensors()
    return runtime.get_input_details()[0], runtime.get_output_details()[0]


def regions(length, core, margin):
    """Shift fixed windows at true image edges while retaining every center exactly once"""
    if length < 1 or core < 1 or margin < 0:
        raise ValueError("Invalid region dimensions")
    window = min(length, core + margin * 2)
    for start in range(0, length, core):
        end = min(length, start + core)
        left = min(max(start - margin, 0), length - window)
        yield start, end, left, left + window


class SplitFace:
    """Preserve the original INT8 feature values at the component boundary"""

    def __init__(self, folder):
        folder = Path(folder)
        self.manifest = json.loads((folder / "split.json").read_text(encoding="utf-8"))
        if self.manifest.get("schema") != SCHEMA or self.manifest.get("margin") != 2:
            raise ValueError("Unsupported split description")
        self.core, self.scale = self.manifest["core"], 8
        self.components = {}
        for name in ("features", "enlargement"):
            entry = self.manifest["components"][name]
            if Path(entry["file"]).name != entry["file"]:
                raise ValueError("Component must be a file in the split folder")
            path = folder / entry["file"]
            if sha256(path) != entry["sha256"]:
                raise ValueError("Split component differs from its saved description")
            self.components[name] = interpreter(path)
        a = self.components["features"].get_output_details()[0]
        b = self.components["enlargement"].get_input_details()[0]
        if a["dtype"] != np.int8 or b["dtype"] != np.int8 or a["quantization"] != b["quantization"]:
            raise ValueError("The components do not share the original INT8 feature units")

    def raw(self, encoded, progress=None):
        """Return the original output units without dequantizing intermediate features"""
        if encoded.dtype != np.int8 or encoded.ndim != 4 or encoded.shape[0] != 1 or encoded.shape[3] != 3:
            raise ValueError("Expected one NHWC INT8 RGB input")
        features, enlargement = self.components["features"], self.components["enlargement"]
        inp, out = resize(features, encoded.shape)
        features.set_tensor(inp["index"], encoded)
        features.invoke()
        cache = features.get_tensor(out["index"])
        height, width = cache.shape[1:3]
        result = np.empty((1, height * 8, width * 8, 3), dtype=np.int8)
        rows, columns = list(regions(height, self.core, 2)), list(regions(width, self.core, 2))
        total, done = len(rows) * len(columns), 0
        for y0, y1, top, bottom in rows:
            for x0, x1, left, right in columns:
                patch = np.ascontiguousarray(cache[:, top:bottom, left:right])
                inp, out = resize(enlargement, patch.shape)
                enlargement.set_tensor(inp["index"], patch)
                enlargement.invoke()
                value = enlargement.get_tensor(out["index"])
                dy, dx = (y0 - top) * 8, (x0 - left) * 8
                result[:, y0*8:y1*8, x0*8:x1*8] = value[:, dy:dy+(y1-y0)*8, dx:dx+(x1-x0)*8]
                done += 1
                if progress:
                    progress(done, total)
        return result

    def __call__(self, photo):
        """Return normalized RGB correction for the existing desktop compositor"""
        values = np.asarray(photo.convert("RGB"), dtype=np.float32)[None] / 255
        inp = self.components["features"].get_input_details()[0]
        scale, zero = inp["quantization"]
        encoded = np.clip(np.rint(values / scale + zero), -128, 127).astype(np.int8)
        raw = self.raw(encoded).astype(np.float32)[0]
        scale, zero = self.components["enlargement"].get_output_details()[0]["quantization"]
        return (raw - zero) * scale
