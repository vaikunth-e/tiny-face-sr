"""Commands for data"""

import json
from pathlib import Path


def register(sub):
    """Register arguments without importing numerical or camera runtimes"""
    scenes = sub.add_parser("scenes")
    scenes.add_argument("--table", required=True, type=Path)
    scenes.add_argument("--output", required=True, type=Path)
    data = sub.add_parser("data")
    ds = data.add_subparsers(dest="action", required=True)
    for name in ("audit", "prepare"):
        d = ds.add_parser(name)
        d.add_argument("--manifest", type=Path, required=True)
        if name == "prepare":
            d.add_argument("--source", type=Path, required=True)
            d.add_argument("--output", type=Path, required=True)


def handle(a):
    """Run the selected operation and return its process exit status"""
    if a.command == "scenes":
        from tinysr.data.scenes import freeze

        freeze(a.table, a.output)
    elif a.command == "data":
        from tinysr.data.pairs import validate_manifest, prepare

        if a.action == "audit":
            print(json.dumps(validate_manifest(a.manifest)[1], indent=2))
        else:
            prepare(a.manifest, a.source, a.output)
    return 0
