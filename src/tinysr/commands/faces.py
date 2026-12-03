"""Commands for faces"""

from pathlib import Path


def register(sub):
    """Register arguments without importing numerical or camera runtimes"""
    face_sr = sub.add_parser("face-sr", help="prepare originals and review face models")
    fs = face_sr.add_subparsers(dest="action", required=True)
    fp = fs.add_parser("prepare")
    fp.add_argument("--source", type=Path, required=True)
    fp.add_argument("--output", type=Path, required=True)
    fp.add_argument(
        "--manifest", type=Path, default=Path("data/manifests/ffhq_20000.json")
    )
    fo = fs.add_parser(
        "offline", help="compare clean FFHQ inputs through the desktop face pipeline"
    )
    fo.add_argument("--data", type=Path, required=True)
    fo.add_argument("--checkpoint", type=Path, required=True)
    fo.add_argument("--output", type=Path, required=True)
    fo.add_argument("--count", type=int, default=6)
    fo.add_argument("--device", default="auto")
    fo.add_argument(
        "--detector", type=Path, default=Path("work/face_models/yunet.onnx")
    )
    fo.add_argument(
        "--crop-comparison",
        action="store_true",
        help="compare landmark and pixel-aligned crop geometry",
    )
    fc = fs.add_parser(
        "reconstruct",
        help="compare deliberately reduced photo crops against original pixels",
    )
    fc.add_argument("--photos", type=Path, nargs="+", required=True)
    fc.add_argument("--checkpoint", type=Path, required=True)
    fc.add_argument("--output", type=Path, required=True)
    fc.add_argument("--device", default="auto")
    fc.add_argument(
        "--detector", type=Path, default=Path("work/face_models/yunet.onnx")
    )
    fc.add_argument(
        "--reduction",
        type=float,
        choices=(1.25, 1.5, 2, 3, 4, 8),
        default=2,
        help="input reduction per dimension; checkpoint determines network scale",
    )
    fc.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"))


def handle(a):
    """Run the selected operation and return its process exit status"""
    if a.action == "reconstruct":
        from tinysr.evaluation.reconstruction import run

        report = run(
            a.photos, a.checkpoint, a.output, a.device, a.detector, a.roi, a.reduction
        )
        return 0 if report["status"] == "complete" else 1
    elif a.action == "offline":
        from tinysr.evaluation.offline_faces import run

        run(
            a.data,
            a.checkpoint,
            a.output,
            a.count,
            a.device,
            a.detector,
            a.crop_comparison,
        )
    elif a.action == "prepare":
        from tinysr.data.face_pairs import prepare

        prepare(a.source, a.output, a.manifest)
    return 0
