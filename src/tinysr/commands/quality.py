"""Commands for quality"""

import json
from pathlib import Path


def register(sub):
    """Register arguments without importing numerical or camera runtimes"""
    quality = sub.add_parser("quality", help="desktop quality ceiling comparison")
    qs = quality.add_subparsers(dest="action", required=True)
    initialize = qs.add_parser("init")
    initialize.add_argument("--scenes", type=Path, required=True)
    initialize.add_argument("--output", type=Path, required=True)
    initialize.add_argument("--reuse-reference", type=Path)
    control = qs.add_parser("control")
    control.add_argument("--source", type=Path, required=True)
    control.add_argument(
        "--manifest", type=Path, default=Path("data/manifests/ffhq_20000.json")
    )
    control.add_argument("--count", type=int, default=8)
    control.add_argument("--output", type=Path, required=True)
    acquire = qs.add_parser("fetch")
    acquire.add_argument("--cache", type=Path, default=Path("work/reference_weights"))
    pre = qs.add_parser("preflight", help="check real accelerator execution")
    pre.add_argument("--device", default="cuda")
    pre.add_argument("--output", type=Path, required=True)
    scene = qs.add_parser(
        "scene", help="freeze a confirmed face and its crop rectangle"
    )
    scene.add_argument("--source", type=Path, required=True)
    scene.add_argument("--roi", nargs=4, type=int, required=True)
    scene.add_argument("--face-confirmed", action="store_true", required=True)
    scene.add_argument("--output", type=Path, required=True)
    setup = qs.add_parser("setup")
    setup.add_argument("--kind", choices=["codeformer"], required=True)
    setup.add_argument("--weights-only", action="store_true")
    setup.add_argument("--root", type=Path, default=Path("work/quality_runtime"))
    setup.add_argument(
        "--configuration", type=Path, default=Path("work/quality_external.json")
    )
    setup.add_argument(
        "--torch-index", default="https://download.pytorch.org/whl/cu126"
    )
    run = qs.add_parser("run")
    run.add_argument("--results", type=Path, required=True)
    run.add_argument(
        "--reference-cache", type=Path, default=Path("work/reference_weights")
    )
    run.add_argument("--device", default="cuda")
    run.add_argument("--models", nargs="+")
    run.add_argument("--external-config", type=Path)
    for action in ("review", "export"):
        command = qs.add_parser(action)
        command.add_argument("--results", type=Path, required=True)
        if action == "review":
            command.add_argument("--available", action="store_true")


def handle(a):
    """Run the selected operation and return its process exit status"""
    from tinysr.evaluation.quality_screen import (
        initialize,
        run_screen,
        prepare_review,
        export_package,
    )

    if a.action == "init":
        initialize(a.scenes, a.output, a.reuse_reference)
    elif a.action == "control":
        from tinysr.evaluation.quality_control import prepare_control

        print(
            "Known-reference screen:",
            prepare_control(a.source, a.manifest, a.output, a.count),
        )
    elif a.action == "fetch":
        from tinysr.models.references import fetch

        fetch(a.cache)
    elif a.action == "scene":
        from tinysr.evaluation.references import freeze_one

        freeze_one(a.source, a.roi, a.output)
    elif a.action == "preflight":
        from tinysr.evaluation.references import preflight

        preflight(a.output, a.device)
    elif a.action == "setup":
        from tinysr.models.quality_setup import setup

        setup(a.kind, a.root, a.configuration, a.torch_index, a.weights_only)
    elif a.action == "run":
        result = run_screen(
            a.results, a.reference_cache, a.device, a.models, a.external_config
        )
        print("Image-free result package:", a.results / "metrics_only.zip")
        return (
            2
            if any(
                (
                    result["candidates"][n] != "complete"
                    for n in a.models or result["requested_models"]
                )
            )
            else 0
        )
    elif a.action == "review":
        print(json.dumps(prepare_review(a.results, a.available), indent=2))
        print("Review CSV:", a.results / "local_only/review.csv")
    else:
        if (a.results / "local_only/blind_key.json").exists():
            prepare_review(a.results)
        print("Image-free result package:", export_package(a.results))
    return 0
