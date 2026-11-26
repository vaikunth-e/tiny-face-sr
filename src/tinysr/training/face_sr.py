"""Portable face pairs and resumable validation-driven desktop training"""

from io import BytesIO
import json
import math
from pathlib import Path
import shutil
import zipfile

import numpy as np
from PIL import Image, ImageFilter

from tinysr.common.io import sha256, write_json
from tinysr.common.device import select_device
from tinysr.data.pairs import validate_manifest
from tinysr.training.engine import atomic_save, BatchOrder


DEFAULT_CONFIG = Path("configs/face_sr.json")


def prepare(source, output, manifest=Path("data/manifests/ffhq_20000.json")):
    """Stage only training/validation originals with portable pixel identities"""
    membership, _ = validate_manifest(manifest)
    rows = [r for r in membership["pairs"] if r["split"] in ("train", "val")]
    output = Path(output)
    identity = {"membership": sha256(manifest), "size": 1024}
    if output.exists():
        if not (output / "preparation.json").exists() or json.loads((output / "preparation.json").read_text()) != identity:
            raise ValueError("Existing data directory has a different preparation identity")
    else:
        output.mkdir(parents=True)
        write_json(output / "preparation.json", identity)
    index = {}
    for path in Path(source).rglob("*.png"):
        if path.stem.isdigit():
            number = int(path.stem)
            if number in index:
                raise ValueError("Ambiguous original image ID")
            index[number] = path
    prepared = []
    for position, row in enumerate(rows, 1):
        number = int(row["id"])
        if number not in index:
            raise FileNotFoundError(f"Missing original image ID {number}")
        original = index[number]
        digest = sha256(original)
        path = output / row["split"] / f"{number:05}.png"
        receipt = path.with_suffix(".json")
        if path.exists():
            if not receipt.exists():
                raise ValueError("Existing staged image lacks its receipt")
            record = json.loads(receipt.read_text())
            if record["source_sha256"] != digest or record["sha256"] != sha256(path):
                raise ValueError("Prepared image or original has changed")
        else:
            with Image.open(original) as image:
                if image.size != (1024, 1024):
                    raise ValueError("Use original aligned 1024×1024 FFHQ images")
                image.load()
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(".part")
            shutil.copyfile(original, partial)
            partial.replace(path)
            record = {"source_sha256": digest, "sha256": sha256(path)}
            write_json(receipt, record)
        prepared.append({"id": number, "split": row["split"], "path": path.relative_to(output).as_posix(), "sha256": record["sha256"]})
        if position == 1 or position % 100 == 0:
            print(f"Prepared {position}/{len(rows)} originals", flush=True)
    write_json(output / "pairs.json", {"schema": "tinysr.face_pairs.v1", "rows": prepared, "membership": identity["membership"]})
    print("Prepared data:", output, flush=True)


class FacePairs:
    """Derive reproducible 128-pixel observations from genuine HR targets"""

    def __init__(self, root, rows, size):
        self.root, self.rows, self.size = Path(root), rows, size

    def __len__(self):
        return len(self.rows)

    def sample(self, index, seed, degraded=True, augment=False):
        import torch

        rng = np.random.default_rng(seed)
        with Image.open(self.root / self.rows[index]["path"]) as image:
            high = image.convert("RGB")
        if high.size != (self.size * 8, self.size * 8):
            raise ValueError("Unexpected high-resolution target geometry")
        if augment and rng.random() < 0.5:
            high = high.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        working = high
        if degraded:
            working = working.filter(ImageFilter.GaussianBlur(float(rng.uniform(0, 0.7)) * 8))
        low = working.resize((self.size, self.size), Image.Resampling.BICUBIC)
        if degraded:
            pixels = np.asarray(low).astype(np.float32) / 255
            pixels += rng.normal(0, rng.uniform(0, 0.015), pixels.shape)
            low = Image.fromarray(np.clip(np.floor(pixels * 255 + 0.5), 0, 255).astype(np.uint8))
            buffer = BytesIO()
            low.save(buffer, format="JPEG", quality=int(rng.integers(70, 101)))
            with Image.open(BytesIO(buffer.getvalue())) as encoded:
                low = encoded.convert("RGB")
        base = low.resize(high.size, Image.Resampling.BICUBIC)
        def tensor(image):
            return torch.from_numpy(np.asarray(image).transpose(2, 0, 1).copy()).float() / 255
        return tuple(tensor(image) for image in (low, base, high))


def validate(model, dataset, device):
    """Measure fixed clean and degraded validation inputs without training them"""
    import torch
    import torch.nn.functional as F

    model.eval()
    totals = {}
    with torch.inference_mode():
        for degraded in (False, True):
            errors, psnrs = [], []
            for index in range(len(dataset)):
                batch = [x[None].to(device) for x in dataset.sample(index, 70000 + index, degraded)]
                prediction = model(batch[0], batch[1])
                errors.append(float(F.l1_loss(prediction, batch[2])))
                mse = float(F.mse_loss(prediction.clamp(0, 1), batch[2]))
                psnrs.append(-10 * math.log10(max(mse, 1e-12)))
                if index % 25 == 0:
                    print(f"Validation {'degraded' if degraded else 'clean'} {index + 1}/{len(dataset)}", flush=True)
            prefix = "degraded" if degraded else "clean"
            totals[prefix + "_l1"] = sum(errors) / len(errors)
            totals[prefix + "_psnr_rgb"] = sum(psnrs) / len(psnrs)
    if not all(math.isfinite(value) for value in totals.values()):
        raise ValueError("Nonfinite validation score")
    return totals


def export_metrics(output, history, status):
    """Build a numeric-only package rather than archiving the run directory"""
    public = {"schema": "tinysr.face_training.v1", "stage": "l1", "status": status,
              "history": history, "camera_hr_ground_truth": False}
    destination = Path(output) / "metrics_only.zip"
    temporary = destination.with_suffix(".tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        info = zipfile.ZipInfo("metrics.json")
        archive.writestr(info, json.dumps(public, allow_nan=False, indent=2))
    temporary.replace(destination)


def save_review(model, dataset, output, device):
    """Keep three fixed validation comparisons local, replacing the latest preview"""
    import torch

    folder = Path(output) / "local_only/review"
    folder.mkdir(parents=True, exist_ok=True)
    model.eval()
    with torch.inference_mode():
        for index in range(min(3, len(dataset))):
            low, base, high = dataset.sample(index, 70000 + index, True)
            prediction = model(low[None].to(device), base[None].to(device))[0].cpu().clamp(0, 1)
            images = []
            for tensor in (base, prediction, high):
                pixels = tensor.mul(255).round().byte().permute(1, 2, 0).numpy()
                images.append(Image.fromarray(pixels))
            sheet = Image.new("RGB", (images[0].width * 3, images[0].height))
            for column, image in enumerate(images):
                sheet.paste(image, (column * image.width, 0))
            sheet.save(folder / f"validation_{index + 1:03}.png")


def _run(data, output, config=DEFAULT_CONFIG, device="cuda", epochs_per_job=1):
    """Resume the L1 stage until a floor-LR plateau or an administrative boundary"""
    import torch
    import torch.nn.functional as F
    from tinysr.models.face_sr import FaceSR

    cfg = json.loads(Path(config).read_text()) if isinstance(config, (str, Path)) else dict(config)
    if cfg["input_size"] != 128 or epochs_per_job < 1 or cfg["batch_size"] < 1 or cfg["checkpoint_every"] < 1:
        raise ValueError("Invalid face training geometry or job boundary")
    if not (0 < cfg["minimum_learning_rate"] < cfg["learning_rate"] and 0 < cfg["relative_improvement"] < 1):
        raise ValueError("Invalid plateau configuration")
    if min(cfg["plateau_patience"], cfg["floor_patience"], cfg["maximum_epochs"]) < 1:
        raise ValueError("Invalid epoch or patience limit")
    data, output = Path(data), Path(output)
    document = json.loads((data / "pairs.json").read_text())
    rows = document["rows"]
    ids = [int(row["id"]) for row in rows]
    if len(set(ids)) != len(ids) or any(row["split"] not in ("train", "val") for row in rows):
        raise ValueError("Duplicate IDs or reserved test data in training bundle")
    for index, row in enumerate(rows):
        relative = Path(row["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Dataset paths must remain within the portable bundle")
        if sha256(data / relative) != row["sha256"]:
            raise ValueError("Prepared data fingerprint changed")
        if index % 100 == 0:
            print(f"Verified data {index + 1}/{len(rows)}", flush=True)
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    if len(train_rows) < cfg["batch_size"] or not val_rows:
        raise ValueError("Insufficient training or validation data")
    training, validation = [FacePairs(data, r, cfg["input_size"]) for r in (train_rows, val_rows)]
    device = select_device(device)
    torch.manual_seed(cfg["seed"])
    torch.use_deterministic_algorithms(True)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(cfg["seed"])
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model = FaceSR(cfg["channels"], cfg["blocks"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    order = BatchOrder(len(training), cfg["seed"] + 17)
    steps_per_epoch = len(training) // cfg["batch_size"]
    identity = {"config": cfg, "data": sha256(data / "pairs.json"), "torch": str(torch.__version__),
                "device": device, "code": {p.name: sha256(p) for p in (Path(__file__), Path(__file__).parents[1] / "models/face_sr.py", Path(__file__).with_name("engine.py"))}}
    last = output / "last.pt"
    state = {"step": 0, "epoch": 0, "bad": 0, "best": float("inf"), "anchor": float("inf"),
             "history": [], "status": "running"}
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError("Resume config, data, runtime or code changed")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        order.load_state_dict(saved["order"])
        torch.set_rng_state(saved["rng"])
        if device.startswith("cuda"):
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        state = saved["state"]
    elif output.exists():
        raise FileExistsError("Output exists without a resumable checkpoint")
    else:
        output.mkdir(parents=True)

    def checkpoint():
        atomic_save(last, {"identity": identity, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                          "order": order.state_dict(), "rng": torch.get_rng_state(),
                          "cuda_rng": torch.cuda.get_rng_state_all() if device.startswith("cuda") else [], "state": state})
        export_metrics(output, state["history"], state["status"])

    if not state["history"]:
        checkpoint()
        metrics = validate(model, validation, device)
        state["best"] = state["anchor"] = metrics["degraded_l1"]
        state["history"].append({"epoch": 0, "step": 0, "learning_rate": cfg["learning_rate"], **metrics})
        atomic_save(output / "best.pt", {"model_config": cfg, "model_state": model.state_dict(), "epoch": 0})
        checkpoint()
        save_review(model, validation, output, device)
    target_epoch = min(cfg["maximum_epochs"], state["epoch"] + epochs_per_job)
    if state["status"] in ("plateau", "maximum_epochs"):
        print("Run already stopped:", state["status"], flush=True)
        return
    try:
        while state["epoch"] < target_epoch:
            end = (state["epoch"] + 1) * steps_per_epoch
            while state["step"] < end:
                step = state["step"] + 1
                indices = order.next(cfg["batch_size"])
                batch = [training.sample(i, cfg["seed"] + step * cfg["batch_size"] + j,
                                         degraded=(step + j) % 4 != 0, augment=True) for j, i in enumerate(indices)]
                low, base, high = [torch.stack([row[k] for row in batch]).to(device) for k in range(3)]
                model.train()
                optimizer.zero_grad(set_to_none=True)
                loss = F.l1_loss(model(low, base), high)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                loss.backward()
                optimizer.step()
                state["step"] = step
                if step % 25 == 0:
                    print(f"Update {step} · epoch {state['epoch'] + 1} · L1 {float(loss.detach()):.6f}", flush=True)
                if step % cfg["checkpoint_every"] == 0:
                    checkpoint()
                    print("Saved update", step, flush=True)
            metrics = validate(model, validation, device)
            state["epoch"] += 1
            value = metrics["degraded_l1"]
            if value < state["best"]:
                state["best"] = value
                atomic_save(output / "best.pt", {"model_config": cfg, "model_state": model.state_dict(), "epoch": state["epoch"]})
            if value < state["anchor"] * (1 - cfg["relative_improvement"]):
                state["anchor"], state["bad"] = value, 0
            else:
                state["bad"] += 1
            rate = optimizer.param_groups[0]["lr"]
            if rate > cfg["minimum_learning_rate"] and state["bad"] >= cfg["plateau_patience"]:
                rate = max(cfg["minimum_learning_rate"], rate / 2)
                for group in optimizer.param_groups:
                    group["lr"] = rate
                state["bad"] = 0
                print("Learning rate reduced to", rate, flush=True)
            elif rate <= cfg["minimum_learning_rate"] and state["bad"] >= cfg["floor_patience"]:
                state["status"] = "plateau"
            state["history"].append({"epoch": state["epoch"], "step": state["step"], "learning_rate": rate, **metrics})
            if state["epoch"] >= cfg["maximum_epochs"] and state["status"] != "plateau":
                state["status"] = "maximum_epochs"
            checkpoint()
            write_json(output / "history.json", state["history"])
            save_review(model, validation, output, device)
            print("Epoch", state["epoch"], metrics, state["status"], flush=True)
            if state["status"] != "running":
                break
    except KeyboardInterrupt:
        # retain the most recent fully published optimizer/sampler checkpoint
        export_metrics(output, state["history"], "interrupted")
        raise
    print("Job boundary reached; resume the same output to continue" if state["status"] == "running" else "Training stopped: " + state["status"], flush=True)


def run(data, output, config=DEFAULT_CONFIG, device="cuda", epochs_per_job=1):
    """Serialize writers and stop cleanly at Slurm's pre-timeout warning"""
    import signal

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(output.name + ".training.lock")
    with lock.open("x") as stream:
        stream.write("active training writer\n")
    previous = None
    def interrupted(signum, frame):
        raise KeyboardInterrupt("Slurm job time boundary")
    try:
        if hasattr(signal, "SIGUSR1"):
            previous = signal.signal(signal.SIGUSR1, interrupted)
        return _run(data, output, config, device, epochs_per_job)
    except KeyboardInterrupt:
        print("Paused; resume this output from its last fully saved update", flush=True)
        return
    finally:
        if previous is not None:
            signal.signal(signal.SIGUSR1, previous)
        lock.unlink(missing_ok=True)


def review(photo, checkpoint, output, face=None, device="auto"):
    """Inspect a returned checkpoint on one local photo without sending it to Unity"""
    import torch
    from tinysr.camera.faces import detect_faces
    from tinysr.camera.alignment import crop_from_face, compose_aligned
    from tinysr.models.face_sr import FaceSR

    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a new review directory")
    with Image.open(photo) as image:
        source = image.convert("RGB")
    if source.size != (320, 240):
        raise ValueError("Use an original 320×240 camera photo")
    found = detect_faces(source)
    if not found:
        raise ValueError("No face found in this photo")
    if face is None and len(found) != 1:
        raise ValueError(f"Found {len(found)} faces; explicitly supply --face 1, 2, ...")
    index = 0 if face is None else face - 1
    if not 0 <= index < len(found):
        raise ValueError("Face number is outside the detection list")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = state["model_config"]
    selected = select_device(device)
    model = FaceSR(cfg["channels"], cfg["blocks"]).to(selected).eval()
    model.load_state_dict(state["model_state"], strict=True)
    def predict(canonical):
        low = torch.from_numpy(np.asarray(canonical).transpose(2,0,1).copy()).float()[None].to(selected) / 255
        base_image = canonical.resize((1024,1024), Image.Resampling.BICUBIC)
        base = torch.from_numpy(np.asarray(base_image).transpose(2,0,1).copy()).float()[None].to(selected) / 255
        with torch.inference_mode():
            delta = model(low, base) - base
        return delta[0].permute(1,2,0).cpu().numpy()
    crop = crop_from_face(found[index])
    final = compose_aligned(source, crop, predict, size=128, scale=8)
    output.mkdir(parents=True)
    crop.sample(source,128).save(output / "face_input.png")
    source.resize((2560,1920), Image.Resampling.BICUBIC).save(output / "bicubic_8x.png")
    final.save(output / "model_8x.png")
    print("Local review images:", output, flush=True)
