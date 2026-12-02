"""One command interface for data, desktop models, and camera execution"""

import argparse, json
from pathlib import Path


def main(argv=None):
    """Load heavy numerical and camera dependencies only for the selected operation"""
    p = argparse.ArgumentParser(prog="tinysr", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("capabilities", help="show portable local runtime capabilities")
    model = sub.add_parser("models")
    ms = model.add_subparsers(dest="action", required=True)
    ms.add_parser("audit")
    verify = ms.add_parser("verify")
    verify.add_argument("--output", required=True, type=Path)
    prune = ms.add_parser("prune")
    prune.add_argument("--source", choices=["C16", "C24", "C32"], required=True)
    prune.add_argument("--keep", type=int, required=True)
    prune.add_argument("--output", required=True, type=Path)
    conv = ms.add_parser("convert")
    conv.add_argument("--checkpoint", type=Path, required=True)
    conv.add_argument("--calibration", type=Path)
    conv.add_argument("--output", type=Path, required=True)
    camera = sub.add_parser("camera")
    cs = camera.add_subparsers(dest="action", required=True)
    viewer = cs.add_parser("view", help="preview, capture and upscale photos")
    viewer.add_argument("--port", help="camera port to open at startup")
    viewer.add_argument("--face-model", type=Path, default=Path("work/face_models/yunet.onnx"))
    face_fetch = cs.add_parser("fetch-detector", help="download the pinned YuNet model")
    face_fetch.add_argument("--output", type=Path, default=Path("work/face_models/yunet.onnx"))
    viewer.add_argument("--photos", type=Path, default=Path("work/camera_photos"))
    viewer.add_argument("--device", default="auto", help="C16 device: auto, cuda or cpu")
    viewer.add_argument("--benchmark", type=Path, help="save a 60-second preview FPS report")
    for name in ("run", "capture", "resources"):
        c = cs.add_parser(name)
        c.add_argument("--port", required=True)
        c.add_argument("--output", required=True, type=Path)
        if name == "resources":
            c.add_argument("--with-c16", action="store_true")
        if name == "run":
            c.add_argument(
                "--mode", choices=["manual", "auto", "bicubic"], default="auto"
            )
            c.add_argument("--manual", nargs=4, type=int)
            c.add_argument("--head-size", type=int, default=140)
            c.add_argument(
                "--model-path", default="/tinysr_rt1062/c16/residual_int8.tflite"
            )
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
    train = sub.add_parser("train")
    train.add_argument("--config", required=True, type=Path)
    train.add_argument("--manifest", required=True, type=Path)
    train.add_argument("--data-root", required=True, type=Path)
    train.add_argument("--output", required=True, type=Path)
    train.add_argument("--device", default="cuda")
    train.add_argument("--stop-at", type=int)
    detection = sub.add_parser("score-detections")
    detection.add_argument("--truth", required=True, type=Path)
    detection.add_argument("--predictions", required=True, type=Path)
    detection.add_argument("--output", required=True, type=Path)
    reference = sub.add_parser("reference", help="desktop quality-reference experiment")
    rs = reference.add_subparsers(dest="action", required=True)
    pre = rs.add_parser("preflight")
    pre.add_argument("--device", default="cuda")
    pre.add_argument(
        "--output", type=Path, default=Path("work/reference_preflight.json")
    )
    download = rs.add_parser("fetch")
    download.add_argument("--cache", type=Path, default=Path("work/reference_weights"))
    scene = rs.add_parser("scene")
    scene.add_argument("--source", type=Path, required=True)
    scene.add_argument("--roi", nargs=4, type=int, required=True)
    scene.add_argument("--face-confirmed", action="store_true", required=True)
    scene.add_argument("--output", type=Path, required=True)
    evaluate = rs.add_parser("compare")
    evaluate.add_argument("--scenes", type=Path, required=True)
    evaluate.add_argument("--cache", type=Path, default=Path("work/reference_weights"))
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--device", default="cuda")
    evaluate.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    package = rs.add_parser("export")
    package.add_argument("--results", type=Path, required=True)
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
    acquire.add_argument("--weights", type=Path, default=Path("work/quality_weights"))
    setup = qs.add_parser("setup")
    setup.add_argument("--kind", choices=["codeformer", "supir"], required=True)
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
    run.add_argument("--weights", type=Path, default=Path("work/quality_weights"))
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
    face_sr = sub.add_parser("face-sr", help="prepare and train the desktop 8x face model")
    fs = face_sr.add_subparsers(dest="action", required=True)
    fp = fs.add_parser("prepare")
    fp.add_argument("--source", type=Path, required=True)
    fp.add_argument("--output", type=Path, required=True)
    fp.add_argument("--manifest", type=Path, default=Path("data/manifests/ffhq_20000.json"))
    fr = fs.add_parser("run")
    fr.add_argument("--data", type=Path, required=True)
    fr.add_argument("--output", type=Path, required=True)
    fr.add_argument("--config", type=Path, default=Path("configs/face_sr.json"))
    fr.add_argument("--device", default="cuda")
    fr.add_argument("--epochs-per-job", type=int, default=1)
    fv = fs.add_parser("review")
    fv.add_argument("--photo", type=Path, required=True)
    fv.add_argument("--checkpoint", type=Path, required=True)
    fv.add_argument("--output", type=Path, required=True)
    fv.add_argument("--face", type=int)
    fv.add_argument("--device", default="auto")
    fo = fs.add_parser("offline", help="compare clean FFHQ inputs through the desktop face pipeline")
    fo.add_argument("--data", type=Path, required=True)
    fo.add_argument("--checkpoint", type=Path, required=True)
    fo.add_argument("--output", type=Path, required=True)
    fo.add_argument("--count", type=int, default=6)
    fo.add_argument("--device", default="auto")
    fo.add_argument("--detector", type=Path, default=Path("work/face_models/yunet.onnx"))
    fo.add_argument("--crop-comparison", action="store_true", help="compare landmark and pixel-aligned crop geometry")
    fc = fs.add_parser("reconstruct", help="compare deliberately reduced photo crops against original pixels")
    fc.add_argument("--photos", type=Path, nargs="+", required=True)
    fc.add_argument("--checkpoint", type=Path, required=True)
    fc.add_argument("--output", type=Path, required=True)
    fc.add_argument("--device", default="auto")
    fc.add_argument("--detector", type=Path, default=Path("work/face_models/yunet.onnx"))
    fc.add_argument("--reduction", type=float, choices=(1.25, 1.5, 2, 3, 4, 8), default=2, help="input reduction per dimension; network remains 8x")
    fc.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"))
    campaign = sub.add_parser("campaign", help="explicit generative training campaign and full-output review")
    ca = campaign.add_subparsers(dest="action", required=True)
    cp = ca.add_parser("plan")
    cp.add_argument("--output", type=Path, required=True)
    cp.add_argument("--seed", type=int, default=1337)
    cp.add_argument("--candidates", nargs="+")
    cv = ca.add_parser("assets")
    cv.add_argument("--vgg", type=Path, required=True)
    cd = ca.add_parser("audit")
    cd.add_argument("--data", type=Path, required=True)
    cd.add_argument("--output", type=Path, required=True)
    for action in ("run", "submit"):
        command = ca.add_parser(action)
        for key in ("plan", "root", "data", "audit", "vgg", "original"):
            command.add_argument("--" + key, type=Path, required=True)
        if action == "run":
            command.add_argument("--node", required=True)
            command.add_argument("--device", default="cuda")
            command.add_argument("--until-epoch", type=int)
        else:
            command.add_argument("--partition", default="gpu-highvram")
            command.add_argument("--constraint")
            command.add_argument("--account")
            command.add_argument("--time", default="5-00:00:00")
            command.add_argument("--dry-run", action="store_true")
            command.add_argument("--until-epoch", type=int)
    cs = ca.add_parser("status")
    cs.add_argument("--plan", type=Path, required=True)
    cs.add_argument("--root", type=Path, required=True)
    cr = ca.add_parser("review")
    cr.add_argument("--photos", type=Path, nargs="+", required=True)
    cr.add_argument("--checkpoint", type=Path, required=True)
    cr.add_argument("--output", type=Path, required=True)
    cr.add_argument("--device", default="auto")
    cr.add_argument("--roi", type=int, nargs=4)
    cf = ca.add_parser("preflight")
    cf.add_argument("--plan", type=Path, required=True)
    cf.add_argument("--vgg", type=Path, required=True)
    cf.add_argument("--output", type=Path, required=True)
    cf.add_argument("--device", default="cuda")
    cc = ca.add_parser("collect")
    cc.add_argument("--root", type=Path, required=True)
    cc.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    if a.command == "campaign":
        from tinysr.training import campaign
        if a.action == "plan":
            campaign.make_plan(a.output, a.seed, a.candidates)
        elif a.action == "assets":
            from tinysr.training.campaign_losses import fetch_vgg
            from tinysr.training.campaign_metrics import fetch_metrics
            fetch_vgg(a.vgg)
            fetch_metrics(Path(a.vgg).parent)
        elif a.action == "audit":
            from tinysr.training.campaign_data import audit
            audit(a.data, a.output)
        elif a.action == "preflight":
            campaign.preflight(a.plan, a.vgg, a.output, a.device)
        elif a.action == "collect":
            campaign.collect(a.root, a.output)
        elif a.action == "run":
            return campaign.execute_node(a.plan, a.node, a.root, a.data, a.audit, a.vgg, a.original, a.device, a.until_epoch)
        elif a.action == "submit":
            campaign.submit(a.plan, a.root, a.data, a.audit, a.vgg, a.original, a.partition,
                            a.constraint, a.account, a.time, a.dry_run, a.until_epoch)
        elif a.action == "status":
            campaign.status(a.plan, a.root)
        else:
            from tinysr.evaluation.campaign_review import local_review
            result = local_review(a.photos, a.checkpoint, a.output, a.device, a.roi)
            return 0 if result['status'] == 'complete' else 1
        return 0
    if a.command == "face-sr":
        from tinysr.training import face_sr

        if a.action == "reconstruct":
            from tinysr.evaluation.reconstruction import run

            report = run(a.photos, a.checkpoint, a.output, a.device, a.detector, a.roi, a.reduction)
            return 0 if report["status"] == "complete" else 1
        elif a.action == "offline":
            from tinysr.evaluation.offline_faces import run

            run(a.data, a.checkpoint, a.output, a.count, a.device, a.detector, a.crop_comparison)
        elif a.action == "prepare":
            face_sr.prepare(a.source, a.output, a.manifest)
        elif a.action == "run":
            face_sr.run(a.data, a.output, a.config, a.device, a.epochs_per_job)
        else:
            face_sr.review(a.photo, a.checkpoint, a.output, a.face, a.device)
        return 0
    if a.command == "capabilities":
        from tinysr.common.device import environment

        print(json.dumps(environment(), indent=2))
    elif a.command == "models":
        if a.action == "audit":
            from tinysr.models.registry import audit

            print(json.dumps(audit(), indent=2))
        elif a.action == "verify":
            from tinysr.conversion.verify import verify

            verify(a.output)
        elif a.action == "convert":
            from tinysr.conversion.export import export

            export(a.checkpoint, a.output, a.calibration)
        else:
            import torch
            from tinysr.models.registry import model_records, selected_artifact
            from tinysr.models.runtime import TorchResidual
            from tinysr.conversion.pruning import prune_model
            from tinysr.training.engine import atomic_save

            if a.output.exists():
                raise FileExistsError("Preserve prior pruning results")
            record = next(r for r in model_records() if r["id"] == a.source)
            source = TorchResidual(
                selected_artifact(record, "best.pt"), record["channels"]
            ).model
            student, indices = prune_model(source, a.keep)
            atomic_save(
                a.output,
                {
                    "model_config": {
                        "variant": "residual",
                        "channels": a.keep,
                        "blocks": 2,
                        "scale": 4,
                    },
                    "model_state": student.state_dict(),
                    "step": 0,
                    "kept_channels": indices,
                    "quality_validated": False,
                },
            )
    elif a.command == "camera":
        if a.action == "view":
            from tinysr.camera.viewer import launch

            launch(a.port, photos=a.photos, device=a.device, benchmark=a.benchmark, face_model=a.face_model)
        elif a.action == "fetch-detector":
            from tinysr.camera.faces import fetch_detector

            print("Verified face detector:", fetch_detector(a.output))
        elif a.action == "capture":
            from tinysr.camera.capture import capture

            capture(a.port, a.output)
        elif a.action == "resources":
            from tinysr.camera.resources import probe

            probe(a.port, a.output, a.with_c16)
        else:
            from tinysr.camera.program import board_program
            from tinysr.camera.session import run_camera
            from tinysr.camera.results import save_results

            if a.output.exists():
                raise FileExistsError("Use a new camera run directory")
            script = board_program(
                mode=a.mode,
                manual=a.manual,
                head_size=a.head_size,
                model_path=a.model_path,
            )
            result, images = run_camera(a.port, script)
            save_results(a.output, result, images, script)
            if result["host_state"] != "completed":
                return 2
    elif a.command == "scenes":
        from tinysr.data.scenes import freeze

        freeze(a.table, a.output)
    elif a.command == "data":
        from tinysr.data.pairs import validate_manifest, prepare

        if a.action == "audit":
            print(json.dumps(validate_manifest(a.manifest)[1], indent=2))
        else:
            prepare(a.manifest, a.source, a.output)
    elif a.command == "compare":
        from tinysr.evaluation.compare import compare

        compare(a.scenes, a.output, a.backend, device=a.device)
    elif a.command == "review":
        from tinysr.evaluation.review import summarize_review

        print(json.dumps(summarize_review(a.results), indent=2))
    elif a.command == "export":
        from tinysr.evaluation.export import export_metrics

        export_metrics(a.results, a.output)
    elif a.command == "quality":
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
            from tinysr.models.quality import fetch_hats

            fetch_hats(a.weights)
        elif a.action == "setup":
            from tinysr.models.quality_setup import setup

            setup(a.kind, a.root, a.configuration, a.torch_index, a.weights_only)
        elif a.action == "run":
            result = run_screen(
                a.results,
                a.weights,
                a.reference_cache,
                a.device,
                a.models,
                a.external_config,
            )
            print("Image-free result package:", a.results / "metrics_only.zip")
            return (
                2
                if any(
                    result["candidates"][n] != "complete"
                    for n in (a.models or result["requested_models"])
                )
                else 0
            )
        elif a.action == "review":
            print(json.dumps(prepare_review(a.results, a.available), indent=2))
            print("Review CSV:", a.results / "local_only/review.csv")
        else:
            # recompute ratings so an export cannot use a stale review summary
            if (a.results / "local_only/blind_key.json").exists():
                prepare_review(a.results)
            print("Image-free result package:", export_package(a.results))
    elif a.command == "reference":
        if a.action == "fetch":
            from tinysr.models.references import fetch

            fetch(a.cache)
        else:
            from tinysr.evaluation.references import (
                preflight,
                freeze_one,
                compare_references,
                results_package,
            )

            if a.action == "preflight":
                preflight(a.output, a.device)
            elif a.action == "scene":
                freeze_one(a.source, a.roi, a.output)
            elif a.action == "compare":
                compare_references(a.scenes, a.cache, a.output, a.device, a.precision)
                print(
                    "Inference complete; review images locally under",
                    a.output / "local_only",
                )
                print("Image-free result package:", a.output / "metrics_only.zip")
            else:
                print("Image-free result package:", results_package(a.results))
    elif a.command == "score-detections":
        from tinysr.evaluation.detection import score
        from tinysr.common.io import write_json

        if a.output.exists():
            raise FileExistsError("Preserve prior scoring")
        write_json(
            a.output,
            score(
                json.loads(a.truth.read_text()), json.loads(a.predictions.read_text())
            ),
        )
    else:
        from tinysr.training.engine import train

        train(a.config, a.manifest, a.data_root, a.output, a.device, a.stop_at)
    return 0
