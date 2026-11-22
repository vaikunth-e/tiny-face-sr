"""Known-reference validation controls, kept separate from real camera evidence"""

from pathlib import Path

from PIL import Image

from tinysr.common.io import sha256, write_json
from tinysr.data.pairs import validate_manifest
from tinysr.evaluation.quality_screen import initialize


def prepare_control(source, manifest, output, count=8):
    """Use validation membership only to embed a known face pair in a QVGA canvas"""
    source, output = Path(source).resolve(), Path(output).resolve()
    membership, _ = validate_manifest(manifest)
    rows = [r for r in membership["pairs"] if r["split"] == "val"]
    if not 1 <= count <= len(rows):
        raise ValueError("Control count must fit the validation split")
    if output.exists():
        raise FileExistsError("Use a new validation control directory")
    index = {}
    for path in source.rglob("*.png"):
        if path.stem.isdigit():
            identity = int(path.stem)
            if identity in index:
                raise ValueError("Ambiguous source image ID")
            index[identity] = path
    selected = rows[:count]
    if any(int(row["id"]) not in index for row in selected):
        raise FileNotFoundError(
            "Selected validation images are missing from the source tree"
        )
    prepared = output / "local_only/control_inputs"
    prepared.mkdir(parents=True)
    scenes, truths = [], {}
    for position, row in enumerate(selected, 1):
        sid = "scene_%03d" % position
        with Image.open(index[int(row["id"])]) as im:
            if min(im.size) < 560:
                raise ValueError(
                    "Known-reference controls require original images at least 560 pixels per side"
                )
            face = im.convert("RGB").resize((560, 560), Image.Resampling.LANCZOS)
        low = Image.new("RGB", (320, 240), (127, 127, 127))
        high = Image.new("RGB", (1280, 960), (127, 127, 127))
        low.paste(face.resize((140, 140), Image.Resampling.BICUBIC), (110, 50))
        high.paste(face, (440, 200))
        low_path, high_path = prepared / (sid + "_lq.png"), prepared / (sid + "_hr.png")
        low.save(low_path)
        high.save(high_path)
        scenes.append(
            {
                "scene_id": sid,
                "source": str(low_path),
                "source_sha256_local": sha256(low_path),
                "roi": [110, 50, 140, 140],
                "face_confirmed_by_operator": True,
            }
        )
        truths[sid] = {"path": str(high_path), "sha256_local": sha256(high_path)}
    frozen = prepared / "scenes.json"
    write_json(frozen, {"schema": "tinysr.scenes.v1", "scenes": scenes})
    # keep generated pairs beside their independently initialized comparison screen
    screen = output / "screen"
    initialize(frozen, screen)
    write_json(screen / "local_only/control_truth.json", truths)
    for sid, record in truths.items():
        with Image.open(record["path"]) as im:
            im.save(screen / "local_only" / sid / "reference_hr.png")
    return screen


def score_controls(output):
    """Measure interior face reconstruction without calling it camera ground truth"""
    import json
    import numpy as np
    from tinysr.evaluation.compose import paired_metrics

    output = Path(output)
    truth_file = output / "local_only/control_truth.json"
    if not truth_file.exists():
        return None
    truths = json.loads(truth_file.read_text())
    report = json.loads((output / "comparison.json").read_text())
    rows = []
    models = [
        "bicubic",
        *[n for n, s in report["candidates"].items() if s == "complete"],
    ]
    for index, (sid, record) in enumerate(truths.items(), 1):
        if sha256(record["path"]) != record["sha256_local"]:
            raise ValueError("Known-reference control changed")
        with Image.open(record["path"]) as im:
            target = im.convert("RGB").crop((456, 216, 984, 744))
        for name in models:
            # exclude the shared boundary fade from the reconstruction measurement
            with Image.open(output / "local_only" / sid / (name + ".png")) as im:
                predicted = im.convert("RGB").crop((456, 216, 984, 744))
            values = paired_metrics(np.asarray(target), np.asarray(predicted))
            rows.append({"model": name, "scene_index": index, **values})
    result = {
        "scope": "synthetic_validation_interior_face",
        "rows": rows,
        "camera_hr_ground_truth": False,
    }
    write_json(output / "control_scores.json", result)
    return result
