"""Isolated optional upstream runtimes with fixed sources and local acquisition receipts"""

import json
import subprocess
import sys
import urllib.request
import venv
import zipfile
from pathlib import Path

from tinysr.common.io import sha256, write_json
from tinysr.models.quality import EXTERNALS


def _download(url, target):
    """Publish complete downloads only and reject changes to previously recorded weights"""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    receipt = target.with_suffix(target.suffix + ".receipt.json")
    if target.exists():
        prior = json.loads(receipt.read_text()) if receipt.exists() else {}
        if prior.get("sha256") != sha256(target) or prior.get("source_url") != url:
            raise ValueError("Existing weights have no matching acquisition identity")
        return
    partial = target.with_suffix(target.suffix + ".part")
    if partial.exists():
        raise FileExistsError("Preserve the existing partial download before retrying")
    print("Downloading", target.name, flush=True)
    try:
        with (
            urllib.request.urlopen(url, timeout=60) as response,
            partial.open("xb") as output,
        ):
            length = response.headers.get("Content-Length")
            total = 0
            while chunk := response.read(1024 * 1024):
                total += len(chunk)
                if total > 16 * 1024**3:
                    raise ValueError("Checkpoint exceeds the acquisition bound")
                output.write(chunk)
                if total // (256 * 1024**2) != (total - len(chunk)) // (256 * 1024**2):
                    print(target.name, total // 1024**2, "MiB downloaded", flush=True)
            if length is not None and total != int(length):
                raise ValueError("Incomplete checkpoint download")
        partial.replace(target)
        write_json(receipt, {"source_url": url, "sha256": sha256(target)})
    finally:
        partial.unlink(missing_ok=True)


def setup(kind, root, configuration, torch_index, weights_only=False):
    """Prepare external model dependencies without changing the main desktop environment"""
    if kind not in EXTERNALS:
        raise ValueError("Unknown external runtime")
    root = Path(root).resolve() / kind
    root.mkdir(parents=True, exist_ok=True)
    configuration = Path(configuration).resolve()
    status = "failed"
    try:
        if not (3, 10) <= sys.version_info[:2] <= (3, 12):
            raise RuntimeError(
                "The fixed external profiles require Python 3.10 through 3.12"
            )
        url, revision = EXTERNALS[kind]
        checkout = root / "upstream"
        if not checkout.exists():
            if weights_only:
                raise FileNotFoundError(
                    "Complete the runtime installation before weights-only acquisition"
                )
            subprocess.run(
                ["git", "clone", "--no-checkout", url, str(checkout)], check=True
            )
            subprocess.run(
                ["git", "checkout", "--detach", revision], cwd=checkout, check=True
            )
        actual = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=checkout, text=True
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=checkout,
            text=True,
        )
        if actual != revision or dirty:
            raise ValueError("External checkout differs from its fixed clean revision")
        environment = root / "environment"
        if not environment.exists():
            if weights_only:
                raise FileNotFoundError(
                    "Existing external environment is required for weights-only acquisition"
                )
            venv.EnvBuilder(with_pip=True).create(environment)
        interpreter = environment / (
            "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
        )

        def pip(*args):
            """Install into the isolated interpreter unless only reacquiring weights"""
            if not weights_only:
                subprocess.run([str(interpreter), "-m", "pip", *args], check=True)

        pip("install", "setuptools>=69,<81", "wheel")

        def check_imports():
            """Exercise fixed upstream imports before downloading model weights"""
            from tinysr.models import quality_worker

            request = root / "import_request_local.json"
            write_json(
                request, {"root": str(checkout), "kind": kind, "revision": revision}
            )
            with (root / "import_console_local.txt").open(
                "w", encoding="utf-8"
            ) as stream:
                subprocess.run(
                    [
                        str(interpreter),
                        str(Path(quality_worker.__file__).resolve()),
                        str(request),
                        "--check-imports",
                    ],
                    cwd=checkout,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                )

        # fixed compatible torch/vision pairing avoids silently replacing the main runtime
        pip(
            "install", "torch==2.6.0", "torchvision==0.21.0", "--index-url", torch_index
        )
        common = [
            "numpy==1.26.4",
            "Pillow==11.1.0",
            "opencv-python==4.11.0.86",
            "scipy==1.13.1",
            "PyYAML==6.0.2",
            "tqdm",
            "einops==0.7.0",
        ]
        pip(
            "install",
            *common,
            "addict",
            "future",
            "lmdb",
            "requests",
            "scikit-image==0.24.0",
            "tensorboard",
            "yapf",
            "lpips",
        )
        # the worker imports this checkout directly without a second source installer
        check_imports()
        base = "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/"
        checkpoint = checkout / "weights/CodeFormer/codeformer.pth"
        for file, target in [
            ("codeformer.pth", checkpoint),
            (
                "detection_Resnet50_Final.pth",
                checkout / "weights/facelib/detection_Resnet50_Final.pth",
            ),
            (
                "parsing_parsenet.pth",
                checkout / "weights/facelib/parsing_parsenet.pth",
            ),
        ]:
            _download(base + file, target)
        profile = {
            "python": str(interpreter),
            "root": str(checkout),
            "checkpoint": str(checkpoint),
        }
        profiles = (
            json.loads(configuration.read_text()) if configuration.exists() else {}
        )
        profiles[kind] = profile
        write_json(configuration, profiles)
        with (root / "packages_local.txt").open("w", encoding="utf-8") as stream:
            subprocess.run(
                [str(interpreter), "-m", "pip", "freeze"], stdout=stream, check=True
            )
        status = "complete"
        print("External runtime prepared:", kind)
        return profile
    except Exception as exc:
        write_json(root / "setup_failure_local.json", {"error_local": repr(exc)})
        raise
    finally:
        with zipfile.ZipFile(
            root / "setup_metrics.zip", "w", zipfile.ZIP_DEFLATED
        ) as archive:
            info = zipfile.ZipInfo("setup.json")
            archive.writestr(info, json.dumps({"model_family": kind, "status": status}))
