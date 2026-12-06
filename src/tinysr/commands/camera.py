"""Commands for camera"""

from pathlib import Path


def register(sub):
    """Register arguments without importing numerical or camera runtimes"""
    camera = sub.add_parser("camera")
    cs = camera.add_subparsers(dest="action", required=True)
    viewer = cs.add_parser("view", help="preview, capture and upscale photos")
    viewer.add_argument(
        "--backend",
        choices=["desktop", "camera"],
        default="desktop",
        help="desktop processing (default) or the installed camera-owned app",
    )
    app = cs.add_parser(
        "prepare-app", help="write the resident camera app to a new local folder"
    )
    app.add_argument("--output", type=Path, required=True)
    viewer.add_argument("--port", help="camera port to open at startup")
    viewer.add_argument(
        "--face-model", type=Path, default=Path("work/face_models/yunet.onnx")
    )
    face_fetch = cs.add_parser("fetch-detector", help="download the pinned YuNet model")
    face_fetch.add_argument(
        "--output", type=Path, default=Path("work/face_models/yunet.onnx")
    )
    viewer.add_argument("--photos", type=Path, default=Path("work/camera_photos"))
    viewer.add_argument(
        "--device", default="auto", help="C16 device: auto, cuda or cpu"
    )
    viewer.add_argument(
        "--benchmark", type=Path, help="save a 60-second preview FPS report"
    )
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


def handle(a):
    """Run the selected operation and return its process exit status"""
    if a.action == "view":
        if a.backend == "camera":
            from tinysr.camera.service_viewer import launch

            launch(a.port, benchmark=a.benchmark)
        else:
            from tinysr.camera.viewer import launch

            launch(
                a.port,
                photos=a.photos,
                device=a.device,
                benchmark=a.benchmark,
                face_model=a.face_model,
            )
    elif a.action == "prepare-app":
        from tinysr.camera.service import prepare_app

        print("Camera app files:", prepare_app(a.output))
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
            mode=a.mode, manual=a.manual, head_size=a.head_size, model_path=a.model_path
        )
        result, images = run_camera(a.port, script)
        save_results(a.output, result, images, script)
        if result["host_state"] != "completed":
            return 2
    return 0
