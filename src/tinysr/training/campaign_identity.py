"""Frozen face-recognition feedback for controlled GAN fine-tuning"""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from tinysr.common.io import sha256, write_json
from tinysr.models.generative import generator
from .campaign_data import CampaignPairs

METHODS = ("none", "conventional", "bounded", "shuffled", "bicubic", "downscaled")
FACE_WEIGHTS = {
    "vggface2": "20180402-114759-vggface2.pt",
    "casia-webface": "20180408-102900-casia-webface.pt",
}
FACE_HASHES = {
    "vggface2": "281cebca8662831adb987a874bdcb36e73f5b1c6dc5ee5878f305e985625d99b",
    "casia-webface": "7a67afdbbc995fce5e10128675e318799a70698c2f433ba75dd7eb9a2f096e7d",
}


def facenet_class():
    """Load only the upstream recognizer, without its unrelated detector dependencies"""
    import importlib
    from importlib.metadata import distribution
    import sys
    from types import ModuleType

    package = distribution("facenet-pytorch")
    if package.version != "2.5.3":
        raise ValueError("Use facenet-pytorch 2.5.3 in the isolated study environment")
    # the package's normal entry point also imports MTCNN and torchvision
    name = "_tinysr_facenet_models"
    if name not in sys.modules:
        namespace = ModuleType(name)
        namespace.__path__ = [str(package.locate_file("facenet_pytorch/models"))]
        sys.modules[name] = namespace
    return importlib.import_module(name + ".inception_resnet_v1").InceptionResnetV1


class FaceEmbedding(nn.Module):
    """Use fixed FaceNet weights while retaining gradients with respect to RGB"""

    def __init__(self, folder, name):
        super().__init__()
        InceptionResnetV1 = facenet_class()
        classes = 8631 if name == "vggface2" else 10575
        # retain the checkpoint's classifier tensors while returning only embeddings
        self.network = InceptionResnetV1(classify=True, num_classes=classes)
        path = Path(folder)
        weights = torch.load(
            path if path.is_file() else path / FACE_WEIGHTS[name],
            map_location="cpu",
            weights_only=True,
        )
        self.network.load_state_dict(weights, strict=True)
        self.network.classify = False
        self.eval().requires_grad_(False)

    def forward(self, rgb):
        # every model uses the same aligned FFHQ square and fixed RGB normalization
        rgb = F.interpolate(
            rgb.clamp(0, 1), (160, 160), mode="bilinear", align_corners=False
        )
        return F.normalize(self.network((rgb * 255 - 127.5) / 128), dim=1)


def fetch_assets(folder):
    """Fetch two upstream recognizers once and record the exact local weights"""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, filename in FACE_WEIGHTS.items():
        path = folder / filename
        if not path.exists():
            temporary = path.with_suffix(".part")
            url = (
                "https://github.com/timesler/facenet-pytorch/releases/download/"
                "v2.2.9/" + filename
            )
            torch.hub.download_url_to_file(
                url, temporary, hash_prefix=FACE_HASHES[name]
            )
            FaceEmbedding(temporary, name)
            temporary.replace(path)
        FaceEmbedding(folder, name)
        if sha256(path) != FACE_HASHES[name]:
            raise ValueError(
                "A recognizer differs from the verified upstream release asset"
            )
    write_json(folder / "recognizers.json", asset_hashes(folder))


def asset_hashes(folder):
    """Identify recognizer weights without including local paths in metric exports"""
    return {name: sha256(Path(folder) / path) for name, path in FACE_WEIGHTS.items()}


def shuffled_indices(length, seed):
    """Assign each training face another face through one reproducible cycle"""
    if length < 2:
        raise ValueError("The shuffled-threshold ablation needs at least two faces")
    order = torch.randperm(length, generator=torch.Generator().manual_seed(seed))
    mapping = torch.empty(length, dtype=torch.long)
    mapping[order] = order.roll(1)
    return mapping.tolist()


class ShuffledPairs(CampaignPairs):
    """Return a donor's matched inputs without changing the main sample sequence"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.donors = shuffled_indices(len(self), self.seed)

    def __getitem__(self, key):
        index, epoch, mode = key
        # the donor keeps its own augmentation, preserving the epoch's score distribution
        return super().__getitem__(key) + super().__getitem__(
            (self.donors[index], epoch, mode)
        )


def identity_penalty(method, similarity, threshold):
    """Return an always-on distance or a penalty below the selected threshold"""
    if method == "none":
        return similarity.sum() * 0
    if method in ("conventional", "downscaled"):
        return (1 - similarity).mean()
    return F.relu(threshold.detach() - similarity).mean()


class IdentityFeedback:
    """Keep training feedback and independently weighted evaluation separate"""

    def __init__(self, config, device, embedding_factory=FaceEmbedding):
        self.config = config
        self.method = config["method"]
        if self.method not in METHODS:
            raise ValueError("Unknown identity feedback method")
        if config["weight"] < 0:
            raise ValueError("Identity loss weight must be nonnegative")
        for path, digest in config["files"].items():
            if sha256(path) != digest:
                raise ValueError("An identity study asset changed")
        self.training = embedding_factory(config["assets"], "vggface2").to(device)
        self.evaluation = embedding_factory(config["assets"], "casia-webface").to(
            device
        )
        for recognizer in (self.training, self.evaluation):
            recognizer.eval().requires_grad_(False)
        saved = torch.load(config["pixel"], map_location="cpu", weights_only=True)
        self.pixel = generator(saved["model_config"]).to(device)
        self.pixel.load_state_dict(saved["model_state"], strict=True)
        self.pixel.eval().requires_grad_(False)
        self.references = {}

    def loss(self, prediction, low, base, high, donor=()):
        """Backpropagate only through the generated image and the frozen training recognizer"""
        if self.method == "none":
            return prediction.sum() * 0
        if self.method == "downscaled":
            side = self.config["downscaled_size"]
            prediction = F.interpolate(prediction, (side, side), mode="area")
            target = F.interpolate(low, (side, side), mode="area")
        else:
            target = high
        generated = self.training(prediction)
        with torch.no_grad():
            reference = self.training(target)
            threshold = generated.new_zeros(generated.shape[0])
            if self.method in ("bounded", "bicubic", "shuffled"):
                if self.method == "shuffled":
                    donor_low, donor_base, donor_high = donor
                    reference_for_threshold = self.training(donor_high)
                    proxy = self.training(self.pixel(donor_low, donor_base))
                else:
                    reference_for_threshold = reference
                    proxy = self.training(
                        base if self.method == "bicubic" else self.pixel(low, base)
                    )
                threshold = (proxy * reference_for_threshold).sum(1)
        similarity = (generated * reference).sum(1).clamp(-1, 1)
        return identity_penalty(self.method, similarity, threshold)

    @torch.no_grad()
    def measure(self, prediction, low, base, high, key):
        """Score held-out faces with a recognizer unused by the training objective"""
        if key not in self.references:
            reference = self.evaluation(high)
            pixel = self.evaluation(self.pixel(low, base))
            bicubic = self.evaluation(base)
            # a one-percent crop estimates sensitivity to a small framing change
            border = max(1, high.shape[-1] // 100)
            shifted = self.evaluation(high[:, :, border:-border, border:-border])
            tolerance = (1 - (reference * shifted).sum(1)).clamp_min(1e-4)
            self.references[key] = (reference, pixel, bicubic, tolerance)
        reference, pixel, bicubic, tolerance = self.references[key]
        similarity = (self.evaluation(prediction) * reference).sum(1)
        proxy = (pixel * reference).sum(1)
        return {
            "identity_cosine": float(similarity.mean()),
            "pixel_identity_cosine": float(proxy.mean()),
            "bicubic_identity_cosine": float((bicubic * reference).sum(1).mean()),
            "identity_shortfall": float(F.relu(proxy - similarity).mean()),
            "identity_decline_fraction": float(
                (similarity + tolerance < proxy).float().mean()
            ),
            "identity_tolerance": float(tolerance.mean()),
        }


def public_config(config):
    """Describe the loss without exporting paths, embeddings or asset fingerprints"""
    return {
        "method": config["method"],
        "weight": config["weight"],
        "training_recognizer": "facenet_vggface2",
        "evaluation_recognizer": "facenet_casia_webface",
        "downscaled_size": config["downscaled_size"],
        "optimizer_policy": "restart_both_adam_optimizers",
    }


def preflight_identity(plan, features, device):
    """Exercise each configured identity loss with a full-size generator backward pass"""
    import gc
    import time
    from tinysr.models.generative import PatchDiscriminator
    from .campaign_losses import patch_triplet, feature_loss

    results = []
    for node in plan["nodes"]:
        cfg = node["config"]
        if not cfg.get("identity_training"):
            continue
        began = time.monotonic()
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        feedback = IdentityFeedback(cfg["identity_training"], device)
        model = generator(cfg["model"]).to(device)
        saved = torch.load(
            cfg["identity_training"]["checkpoint"],
            map_location="cpu",
            weights_only=True,
        )
        model.load_state_dict(saved["model"], strict=True)
        disc = PatchDiscriminator(cfg["discriminator_width"]).to(device).eval()
        disc.load_state_dict(saved["discriminator"], strict=True)
        disc.requires_grad_(False)
        size = cfg["input_size"]
        low = torch.rand(1, 3, size, size, device=device)
        high = torch.rand(
            1,
            3,
            size * cfg["model"]["scale"],
            size * cfg["model"]["scale"],
            device=device,
        )
        base = F.interpolate(low, high.shape[-2:], mode="bicubic", align_corners=False)
        prediction = model(low, base)
        pp, hp, bp = patch_triplet(prediction, high, base)
        term = feedback.loss(
            prediction, low, base, high, (low.flip(-1), base.flip(-1), high.flip(-1))
        )
        loss = (
            cfg["loss_weights"]["pixel"] * F.l1_loss(prediction, high)
            + cfg["loss_weights"]["perceptual"]
            * feature_loss(features, prediction, high, pp, hp)
            - cfg["loss_weights"]["adversarial"] * disc(pp, bp).mean()
            + cfg["identity_training"]["weight"] * term
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if any(
            p.grad is not None
            for net in (feedback.training, feedback.evaluation, feedback.pixel)
            for p in net.parameters()
        ):
            raise ValueError("A frozen identity reference received parameter gradients")
        score = feedback.measure(
            prediction.detach().clamp(0, 1), low, base, high, "probe"
        )
        if not torch.isfinite(loss) or not all(
            torch.isfinite(torch.tensor(v)) for v in score.values()
        ):
            raise ValueError("Identity preflight produced a nonfinite loss or score")
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        record = {
            "id": node["id"],
            "identity_loss": float(term.detach()),
            "seconds": time.monotonic() - began,
            "peak_allocated_bytes": (
                torch.cuda.max_memory_allocated() if device.startswith("cuda") else None
            ),
            **score,
        }
        results.append(record)
        print("Identity preflight " + str(record), flush=True)
        del (
            feedback,
            model,
            saved,
            disc,
            low,
            high,
            base,
            prediction,
            pp,
            hp,
            bp,
            term,
            loss,
        )
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return results


def prune_reviews(output, history, keep=3):
    """Retain the initial, recent and best-scoring reviews instead of accumulating every epoch"""
    if not history:
        return
    epochs = {0, *(r["epoch"] for r in history[-keep:])}
    for row in history:
        epoch = row["epoch"]
        # retain shared comparison milestones with logarithmic storage growth
        power = epoch > 0 and epoch & (epoch - 1) == 0
        decade = epoch // 10
        if power or (epoch % 10 == 0 and decade > 0 and decade & (decade - 1) == 0):
            epochs.add(epoch)
    epochs.add(min(history, key=lambda r: r["direct_lpips"])["epoch"])
    epochs.add(max(history, key=lambda r: r["direct_identity_cosine"])["epoch"])
    for folder in (Path(output) / "local_only/review").glob("epoch_*"):
        if int(folder.name.split("_")[-1]) not in epochs:
            import shutil

            shutil.rmtree(folder)
    for path in (Path(output) / "snapshots").glob("epoch_*.pt"):
        if int(path.stem.split("_")[-1]) not in epochs:
            path.unlink()
