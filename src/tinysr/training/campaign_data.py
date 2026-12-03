"""One audited portable dataset, sampled reproducibly by epoch and image"""

import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from tinysr.common.io import sha256, write_json
from tinysr.data.pairs import validate_manifest


def audit(data, destination, membership=Path("data/manifests/ffhq_20000.json")):
    """Verify shared originals once on a CPU node before any GPU jobs start"""
    data = Path(data).resolve()
    document = json.loads((data / "pairs.json").read_text())
    known, _ = validate_manifest(membership)
    allowed = {
        (int(r["id"]), r["split"])
        for r in known["pairs"]
        if r["split"] in ("train", "val")
    }
    rows = document["rows"]
    found = {(int(r["id"]), r["split"]) for r in rows}
    if len(found) != len(rows) or found != allowed:
        raise ValueError(
            "Use the complete prepared training/validation bundle, without test images"
        )
    records = []
    for i, row in enumerate(rows):
        path = data / row["path"]
        if (
            Path(row["path"]).is_absolute()
            or ".." in Path(row["path"]).parts
            or not path.resolve().is_relative_to(data)
        ):
            raise ValueError("Image path leaves the prepared data bundle")
        if sha256(path) != row["sha256"]:
            raise ValueError(f"Image fingerprint mismatch at row {i}")
        with Image.open(path) as image:
            image.load()
            if image.size != (1024, 1024):
                raise ValueError("Use original 1024-square images")
        stat = path.stat()
        records.append(
            {"path": row["path"], "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        )
        if i % 200 == 0:
            print(f"Verified {i + 1}/{len(rows)} originals", flush=True)
    write_json(
        destination,
        {
            "schema": "tinysr.campaign_audit.v1",
            "data": str(data),
            "pairs_sha256": sha256(data / "pairs.json"),
            "files": records,
        },
    )


def checked_rows(data, receipt):
    """Reject stale audit receipts cheaply without rehashing all images per job"""
    data = Path(data).resolve()
    record = json.loads(Path(receipt).read_text())
    if (
        record.get("schema") != "tinysr.campaign_audit.v1"
        or record["data"] != str(data)
        or record["pairs_sha256"] != sha256(data / "pairs.json")
    ):
        raise ValueError("Dataset audit is missing or belongs to another bundle")
    for row in record["files"]:
        stat = (data / row["path"]).stat()
        if (stat.st_size, stat.st_mtime_ns) != (row["bytes"], row["mtime_ns"]):
            raise ValueError("An audited image changed; repeat the CPU audit")
    return json.loads((data / "pairs.json").read_text())["rows"]


class CampaignPairs(torch.utils.data.Dataset):
    """Make scale-matched clean pairs without copying the stored originals"""

    def __init__(self, root, rows, scale, size, seed, training=False):
        self.root, self.rows = Path(root), rows
        self.scale, self.size, self.seed, self.training = scale, size, seed, training

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        index, epoch, mode = key
        rng = np.random.default_rng(self.seed + epoch * len(self.rows) + index)
        with Image.open(self.root / self.rows[index]["path"]) as image:
            high = image.convert("RGB").resize(
                (self.size * self.scale,) * 2, Image.Resampling.LANCZOS
            )
        if self.training and rng.random() < 0.5:
            high = high.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        # alternate direct and two-stage reductions for the two 8x input conditions
        nested = self.scale == 8 and (
            mode == "two_step" or (mode == "train" and rng.random() < 0.5)
        )
        observation = (
            high.resize((self.size * 2,) * 2, Image.Resampling.BICUBIC)
            if nested
            else high
        )
        low = observation.resize((self.size,) * 2, Image.Resampling.BICUBIC)
        base = low.resize(high.size, Image.Resampling.BICUBIC)
        return tuple(
            torch.from_numpy(np.asarray(x).transpose(2, 0, 1).copy()).float() / 255
            for x in (low, base, high)
        )


def training_loader(dataset, epoch, start, effective_batch, micro_batch, workers):
    """Recreate the same remaining samples after resume, including prefetched data"""
    order = torch.randperm(
        len(dataset), generator=torch.Generator().manual_seed(dataset.seed + epoch)
    ).tolist()
    usable = len(order) // effective_batch * effective_batch
    keys = [(i, epoch, "train") for i in order[start * effective_batch : usable]]
    # a separate loader generator avoids consuming the model's saved random stream
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=micro_batch,
        sampler=keys,
        num_workers=workers,
        generator=torch.Generator().manual_seed(dataset.seed + epoch + 1),
        pin_memory=True,
        persistent_workers=False,
    )
