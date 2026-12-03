"""Commands for detection"""

import json
from pathlib import Path


def register(sub):
    """Register arguments without importing numerical or camera runtimes"""
    detection = sub.add_parser("score-detections")
    detection.add_argument("--truth", required=True, type=Path)
    detection.add_argument("--predictions", required=True, type=Path)
    detection.add_argument("--output", required=True, type=Path)


def handle(a):
    """Run the selected operation and return its process exit status"""
    from tinysr.evaluation.detection import score
    from tinysr.common.io import write_json

    if a.output.exists():
        raise FileExistsError("Preserve prior scoring")
    write_json(
        a.output,
        score(json.loads(a.truth.read_text()), json.loads(a.predictions.read_text())),
    )
    return 0
