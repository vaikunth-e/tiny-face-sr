"""Stage original face images once for the maintained campaign"""

import json
from pathlib import Path
import shutil

from PIL import Image

from tinysr.common.io import sha256, write_json
from tinysr.data.pairs import validate_manifest


def prepare(source, output, manifest=Path("data/manifests/ffhq_20000.json")):
    """Stage only training/validation originals with portable pixel identities"""
    membership, _ = validate_manifest(manifest)
    rows = [r for r in membership["pairs"] if r["split"] in ("train", "val")]
    output = Path(output)
    identity = {"membership": sha256(manifest), "size": 1024}
    if output.exists():
        if (
            not (output / "preparation.json").exists()
            or json.loads((output / "preparation.json").read_text()) != identity
        ):
            raise ValueError(
                "Existing data directory has a different preparation identity"
            )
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
        prepared.append(
            {
                "id": number,
                "split": row["split"],
                "path": path.relative_to(output).as_posix(),
                "sha256": record["sha256"],
            }
        )
        if position == 1 or position % 100 == 0:
            print(f"Prepared {position}/{len(rows)} originals", flush=True)
    write_json(
        output / "pairs.json",
        {
            "schema": "tinysr.face_pairs.v1",
            "rows": prepared,
            "membership": identity["membership"],
        },
    )
    print("Prepared data:", output, flush=True)
