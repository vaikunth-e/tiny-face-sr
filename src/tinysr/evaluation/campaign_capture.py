"""Freeze a matched comparison from saved validation metrics and review images"""

import json
from pathlib import Path
import shutil
import tempfile
import zipfile

from PIL import Image, ImageDraw

from tinysr.common.io import sha256, write_json
from tinysr.training.campaign import read_plan
from tinysr.training.campaign_engine import export


def capture(plan, root, output, nodes, step=400000):
    """Require every selected checkpoint before publishing one complete evidence folder"""
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError("Choose a new comparison output directory")
    selected = [n for n in read_plan(plan)["nodes"] if n["id"] in nodes]
    if set(nodes) != {n["id"] for n in selected} or step <= 0:
        raise ValueError(
            "Select known objective nodes and a positive comparison update"
        )
    records = []
    for node in selected:
        folder = root / node["id"]
        with zipfile.ZipFile(folder / "metrics_only.zip") as archive:
            metrics = json.loads(archive.read("metrics.json"))
        rows = [r for r in metrics["history"] if r["step"] == step]
        if node["config"]["stage"] != "objective" or len(rows) != 1:
            raise ValueError(f"{node['id']}: validation at update {step} is not ready")
        epoch = rows[0]["epoch"]
        checkpoint = folder / "snapshots" / f"epoch_{epoch:03}.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"{node['id']}: matched checkpoint is missing")
        review = folder / "local_only/review" / f"epoch_{epoch:03}"
        expected = [
            f"{mode}_{i:03}.png"
            for mode in (
                ("direct", "two_step")
                if node["config"]["model"]["scale"] == 8
                else ("direct",)
            )
            for i in range(1, 4)
        ]
        if any(not (review / name).is_file() for name in expected):
            raise FileNotFoundError(
                f"{node['id']}: matched validation review is incomplete"
            )
        records.append((node, metrics, rows[0], checkpoint, expected))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=output.name + "-", dir=output.parent))
    try:
        summary, receipt, panels = [], [], {}
        (temporary / "numeric").mkdir()
        with zipfile.ZipFile(
            temporary / "metrics_only.zip", "w", zipfile.ZIP_DEFLATED
        ) as numeric:
            for node, metrics, row, checkpoint, expected in records:
                name, folder = node["id"], root / node["id"]
                # reuse the numeric export allowlist instead of forwarding arbitrary JSON
                state = {
                    "status": "comparison_checkpoint",
                    "epoch": row["epoch"],
                    "step": step,
                    "history": [r for r in metrics["history"] if r["step"] <= step],
                    "training_seconds": 0.0,
                    "steps_per_epoch": metrics.get("steps_per_epoch"),
                }
                export(temporary / "numeric", node["config"], state)
                with zipfile.ZipFile(temporary / "numeric/metrics_only.zip") as clean:
                    document = json.loads(clean.read("metrics.json"))
                # per-checkpoint elapsed time was not recorded by the original trainer
                document["training_seconds"] = None
                numeric.writestr(name + ".json", json.dumps(document, allow_nan=False))
                summary.append(
                    {
                        "id": name,
                        "epoch": row["epoch"],
                        "step": step,
                        "metrics": document["history"][-1],
                    }
                )
                receipt.append(
                    {
                        "id": name,
                        "checkpoint": str(checkpoint.resolve()),
                        "sha256": sha256(checkpoint),
                    }
                )
                for epoch in sorted({0, row["epoch"] // 2, row["epoch"]}):
                    images = folder / "local_only/review" / f"epoch_{epoch:03}"
                    for filename in expected:
                        source = images / filename
                        if source.is_file():
                            target = (
                                temporary
                                / "local_only"
                                / name
                                / f"epoch_{epoch:03}"
                                / filename
                            )
                            target.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(source, target)
                review = folder / "local_only/review" / f"epoch_{row['epoch']:03}"
                for filename in expected:
                    with Image.open(review / filename) as image:
                        side = image.height - 24
                        model = image.crop((side, 24, side * 2, side + 24))
                        original = image.crop((side * 2, 24, side * 3, side + 24))
                        bicubic = image.crop((0, 24, side, side + 24))
                    key = f"x{node['config']['model']['scale']}_{filename}"
                    panels.setdefault(
                        key, [("HR reference", original), ("Bicubic", bicubic)]
                    ).append((name, model))
        shutil.rmtree(temporary / "numeric")
        for filename, images in panels.items():
            # a contact sheet keeps each output visible without a very wide image
            side = min(384, images[0][1].width)
            columns = min(4, len(images))
            rows = (len(images) + columns - 1) // columns
            sheet = Image.new("RGB", (columns * side, rows * (side + 24)), "white")
            draw = ImageDraw.Draw(sheet)
            for i, (label, image) in enumerate(images):
                x, y = i % columns * side, i // columns * (side + 24)
                draw.text((x + 3, y + 3), label, fill="black")
                sheet.paste(
                    image.resize((side, side), Image.Resampling.LANCZOS), (x, y + 24)
                )
            target = temporary / "local_only/comparison" / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            sheet.save(target)
        write_json(temporary / "summary.json", summary)
        write_json(temporary / "checkpoint_receipt.json", receipt)
        with zipfile.ZipFile(
            temporary / "review.zip", "w", zipfile.ZIP_DEFLATED
        ) as archive:
            for path in sorted((temporary / "local_only").rglob("*.png")):
                archive.write(path, path.relative_to(temporary).as_posix())
        temporary.rename(output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    print(f"Captured {len(records)} models at update {step}: {output}")
    print(
        "metrics_only.zip contains numeric histories; review.zip contains FFHQ review images"
    )
