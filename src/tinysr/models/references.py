"""Official reference checkpoints and direct-RGB whole-frame inference"""

import json, time, urllib.request
from pathlib import Path
import numpy as np
from tinysr.common.io import sha256, write_json
from tinysr.common.device import select_device

REFERENCES = {
    "RealESRNet_x4plus": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth"
    },
    "RealESRGAN_x4plus": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
    },
}
CONFIG = {
    "num_in_ch": 3,
    "num_out_ch": 3,
    "scale": 4,
    "num_feat": 64,
    "num_block": 23,
    "num_grow_ch": 32,
}


def checked_weights(path):
    """Prefer official EMA weights and never fall back to unrestricted pickle loading"""
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("Expected a checkpoint mapping")
    key = "params_ema" if "params_ema" in state else "params"
    if key not in state or not isinstance(state[key], dict):
        raise ValueError("Missing official params_ema or params weights")
    return state[key], key


def fetch(cache):
    """Acquire fixed official release URLs atomically and record local identities"""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    records = {}
    for name, record in REFERENCES.items():
        target = cache / (name + ".pth")
        receipt = cache / (name + ".json")
        if target.exists():
            if not receipt.exists():
                raise ValueError("Cached weights lack an acquisition receipt: " + name)
            prior = json.loads(receipt.read_text())
            if (
                prior.get("sha256") != sha256(target)
                or prior.get("source_url") != record["url"]
            ):
                raise ValueError("Cached checkpoint identity changed: " + name)
            records[name] = prior
            continue
        partial = target.with_suffix(".part")
        if partial.exists():
            partial.unlink()
        print("Downloading", name, flush=True)
        try:
            req = urllib.request.Request(
                record["url"], headers={"User-Agent": "TinySR-reference-evaluation"}
            )
            with (
                urllib.request.urlopen(req, timeout=60) as response,
                partial.open("xb") as output,
            ):
                expected = response.headers.get("Content-Length")
                total = 0
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > 128 * 1024 * 1024:
                        raise ValueError("Checkpoint exceeds expected download bound")
                    output.write(chunk)
                if expected is not None and total != int(expected):
                    raise ValueError("Incomplete checkpoint download")
            weights, key = checked_weights(partial)
            if len(weights) != 702:
                raise ValueError("Unexpected RRDBNet parameter layout")
            del weights
            info = {
                "model": name,
                "source_url": record["url"],
                "sha256": sha256(partial),
                "file_bytes": partial.stat().st_size,
                "state_key": key,
                "architecture": CONFIG,
                "identity_scope": "recorded from official HTTPS acquisition; no upstream signed digest asserted",
            }
            partial.replace(target)
            write_json(receipt, info)
            records[name] = info
        finally:
            partial.unlink(missing_ok=True)
    return records


class ReferenceRGB:
    """Load one full-capacity network and return RGB pixels rather than residuals"""

    def __init__(self, name, cache, device="cuda", precision="fp32"):
        import torch
        from .rrdb import RRDBNet

        if name not in REFERENCES:
            raise ValueError("Unknown reference model")
        self.device = select_device(device)
        if (
            precision not in ("fp32", "fp16")
            or precision == "fp16"
            and not self.device.startswith("cuda")
        ):
            raise ValueError("FP16 is supported only on explicit CUDA inference")
        cache = Path(cache)
        path = cache / (name + ".pth")
        receipt = cache / (name + ".json")
        if not receipt.exists():
            raise FileNotFoundError("Run reference fetch before inference")
        info = json.loads(receipt.read_text())
        if info.get("source_url") != REFERENCES[name]["url"] or info.get(
            "sha256"
        ) != sha256(path):
            raise ValueError("Reference checkpoint identity differs from its receipt")
        weights, key = checked_weights(path)
        self.model = RRDBNet(**CONFIG)
        self.model.load_state_dict(weights, strict=True)
        self.model.eval().to(self.device)
        self.dtype = torch.float16 if precision == "fp16" else torch.float32
        self.model.to(dtype=self.dtype)
        self.metadata = {
            "id": name,
            "checkpoint_sha256": info["sha256"],
            "file_bytes": path.stat().st_size,
            "parameters": sum(p.numel() for p in self.model.parameters()),
            "state_key": key,
            "semantics": "direct_rgb",
            "scope": "whole_frame",
            "precision": precision,
            "architecture": CONFIG,
            "face_enhancement": False,
            "tiling": False,
        }

    def predict(self, rgb):
        """Time synchronized full-frame execution including tensor transfer and readback"""
        import torch

        a = np.asarray(rgb, dtype=np.uint8)
        if a.ndim != 3 or a.shape[2] != 3:
            raise ValueError("Expected RGB input")
        cuda = self.device.startswith("cuda")
        if cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        start = time.perf_counter()
        x = (
            torch.from_numpy(a.transpose(2, 0, 1).copy())
            .unsqueeze(0)
            .to(self.device, dtype=self.dtype)
            / 255
        )
        with torch.inference_mode():
            y = self.model(x)
        if (
            tuple(y.shape) != (1, 3, a.shape[0] * 4, a.shape[1] * 4)
            or not torch.isfinite(y).all()
        ):
            raise ValueError("Invalid direct-RGB reference output")
        result = (
            y[0]
            .float()
            .clamp(0, 1)
            .mul(255)
            .round()
            .byte()
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
        if cuda:
            torch.cuda.synchronize(self.device)
        stats = {
            "wall_ms": (time.perf_counter() - start) * 1000,
            "peak_cuda_allocated_bytes": (
                torch.cuda.max_memory_allocated(self.device) if cuda else None
            ),
            "peak_cuda_reserved_bytes": (
                torch.cuda.max_memory_reserved(self.device) if cuda else None
            ),
            "timing_scope": "one synchronized forward plus input/output transfer; no warmup or distribution estimate",
        }
        return result, stats
