"""Commands for models"""

import json
from pathlib import Path


def register(sub):
    """Register arguments without importing numerical or camera runtimes"""
    model = sub.add_parser("models")
    ms = model.add_subparsers(dest="action", required=True)
    ms.add_parser("audit")
    verify = ms.add_parser("verify")
    verify.add_argument("--output", required=True, type=Path)
    conv = ms.add_parser("convert")
    conv.add_argument("--checkpoint", type=Path, required=True)
    conv.add_argument("--calibration", type=Path)
    conv.add_argument("--output", type=Path, required=True)


def handle(a):
    """Run the selected operation and return its process exit status"""
    if a.action == "audit":
        from tinysr.models.registry import audit

        print(json.dumps(audit(), indent=2))
    elif a.action == "verify":
        from tinysr.conversion.verify import verify

        verify(a.output)
    elif a.action == "convert":
        from tinysr.conversion.export import export

        export(a.checkpoint, a.output, a.calibration)
    return 0
