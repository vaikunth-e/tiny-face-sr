"""Quality-screen candidates and optional full-capacity HAT inference"""

import json
from pathlib import Path

from tinysr.common.device import select_device
from tinysr.common.io import sha256, write_json
from tinysr.models.references import ReferenceRGB, checked_weights

HAT_FOLDER = "https://drive.google.com/drive/folders/1HpmReFfoUqUbnAOQ7rvOeNU3uf_m69w0"
EXTERNALS = {
    "codeformer": (
        "https://github.com/sczhou/CodeFormer.git",
        "b33cc7d639d6545bfcccc7e0bc6ae51f24e79c2b",
    ),
    "supir": (
        "https://github.com/Fanghua-Yu/SUPIR.git",
        "bda91af2000042f8bedfec8897d92917e67c1d88",
    ),
}
CANDIDATES = {
    "RealESRGAN_x4plus": {"kind": "rrdb"},
    "HAT_L_SRx4_ImageNet": {
        "kind": "hat",
        "file": "HAT-L_SRx4_ImageNet-pretrain.pth",
        "drive_id": "1uefIctjoNE3Tg6GTzelesTTshVogQdUf",
    },
    "Real_HAT_GAN_SRx4": {
        "kind": "hat",
        "file": "Real_HAT_GAN_SRx4.pth",
        "drive_id": "1Ma12vCWT27P9M99-s2RXnynKN-OQsBrv",
    },
    "Real_HAT_GAN_SRx4_sharper": {
        "kind": "hat",
        "file": "Real_HAT_GAN_sharper.pth",
        "drive_id": "1EioFq5-mKmv1uqta_Byd9cgXp9SU3zjj",
    },
    "CodeFormer_w05": {"kind": "codeformer", "fidelity": 0.5},
    "CodeFormer_w09": {"kind": "codeformer", "fidelity": 0.9},
    "SUPIR_v0Q": {"kind": "supir", "seed": 1234},
}


def fetch_hats(cache):
    """Acquire only the three selected checkpoints from the authors' model folder"""
    import gdown

    cache = Path(cache).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    hats = {n: r for n, r in CANDIDATES.items() if r["kind"] == "hat"}
    missing = [n for n, r in hats.items() if not (cache / r["file"]).is_file()]
    if missing:
        for name in missing:
            record = hats[name]
            target = cache / record["file"]
            partial = target.with_suffix(".part")
            if partial.exists():
                raise FileExistsError(
                    "Preserve an existing partial download before retrying"
                )
            try:
                print("Downloading", name, flush=True)
                if not gdown.download(
                    id=record["drive_id"], output=str(partial), quiet=False
                ):
                    raise RuntimeError("HAT download failed")
                checked_weights(partial)
                partial.replace(target)
                write_json(
                    cache / (name + ".json"),
                    {
                        "model": name,
                        "sha256": sha256(target),
                        "source_url": HAT_FOLDER,
                        "drive_id": record["drive_id"],
                        "identity_scope": "local acquisition identity, not an upstream signed digest",
                    },
                )
            finally:
                partial.unlink(missing_ok=True)
    result = {}
    for name, record in hats.items():
        target = cache / record["file"]
        receipt = cache / (name + ".json")
        digest = sha256(target)
        if receipt.exists():
            prior = json.loads(receipt.read_text())
            if prior.get("sha256") != digest or prior.get("source_url") != HAT_FOLDER:
                raise ValueError("HAT acquisition identity changed: " + name)
        else:
            checked_weights(target)
            write_json(
                receipt,
                {
                    "model": name,
                    "sha256": digest,
                    "source_url": HAT_FOLDER,
                    "identity_scope": "local acquisition identity, not an upstream signed digest",
                },
            )
        result[name] = digest
    return result


class HatRGB(ReferenceRGB):
    """Reuse RGB conversion and timing with Spandrel's HAT descriptor and padding"""

    def __init__(self, name, cache, device="cuda", precision="fp32"):
        import torch
        from spandrel import ImageModelDescriptor, ModelLoader

        record = CANDIDATES[name]
        if record["kind"] != "hat" or precision != "fp32":
            raise ValueError("The quality HAT control requires FP32")
        path = Path(cache) / record["file"]
        receipt = json.loads((Path(cache) / (name + ".json")).read_text())
        if receipt.get("source_url") != HAT_FOLDER or receipt.get("sha256") != sha256(
            path
        ):
            raise ValueError("HAT weights differ from their acquisition receipt")
        weights, key = checked_weights(path)
        descriptor = ModelLoader().load_from_state_dict(weights)
        if (
            not isinstance(descriptor, ImageModelDescriptor)
            or descriptor.architecture.id != "HAT"
            or descriptor.scale != 4
            or descriptor.input_channels != 3
            or descriptor.output_channels != 3
        ):
            raise ValueError("Expected an RGB x4 HAT checkpoint")
        self.device = select_device(device)
        self.dtype = torch.float32
        self.model = descriptor.to(self.device).eval()
        self.metadata = {
            "checkpoint_sha256": receipt["sha256"],
            "file_bytes": path.stat().st_size,
            "parameters": sum(p.numel() for p in descriptor.model.parameters()),
            "precision": "fp32",
            "semantics": "direct_rgb",
            "state_key": key,
            "scope": "whole_frame",
            "tiling": False,
        }
