"""Commands for evaluation"""

import json
from pathlib import Path


def register(sub):
    """Register arguments without importing numerical or camera runtimes"""
    compare = sub.add_parser("compare")
    compare.add_argument("--scenes", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument("--backend", choices=["fp32", "int8"], default="int8")
    compare.add_argument("--device", default="auto")
    for name in ("review", "export"):
        d = sub.add_parser(name)
        d.add_argument("--results", required=True, type=Path)
        if name == "export":
            d.add_argument("--output", required=True, type=Path)


def handle(a):
    """Run the selected operation and return its process exit status"""
    if a.command == "compare":
        from tinysr.evaluation.compare import compare

        compare(a.scenes, a.output, a.backend, device=a.device)
    elif a.command == "review":
        from tinysr.evaluation.review import summarize_review

        print(json.dumps(summarize_review(a.results), indent=2))
    elif a.command == "export":
        from tinysr.evaluation.export import export_metrics

        export_metrics(a.results, a.output)
    return 0
