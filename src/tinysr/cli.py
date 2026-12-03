"""One command interface for data, desktop models and camera execution"""

import argparse
import importlib


COMMAND_MODULES = {
    "models": "models",
    "camera": "camera",
    "scenes": "data",
    "data": "data",
    "compare": "evaluation",
    "review": "evaluation",
    "export": "evaluation",
    "train": "training",
    "score-detections": "detection",
    "quality": "quality",
    "face-sr": "faces",
    "campaign": "campaign",
}


def main(argv=None):
    """Parse commands first so help does not require optional inference packages"""
    parser = argparse.ArgumentParser(prog="tinysr", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("capabilities", help="show local runtime capabilities")
    modules = {
        name: importlib.import_module("tinysr.commands." + name)
        for name in dict.fromkeys(COMMAND_MODULES.values())
    }
    for module in modules.values():
        module.register(sub)
    args = parser.parse_args(argv)
    if args.command == "capabilities":
        import json
        from tinysr.common.device import environment

        print(json.dumps(environment(), indent=2))
        return 0
    return modules[COMMAND_MODULES[args.command]].handle(args)
