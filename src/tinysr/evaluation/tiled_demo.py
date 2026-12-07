"""Run the existing integer tile schedule on the camera and save its result on the PC"""

import argparse
import re
import secrets
from importlib.resources import files
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from tinysr.common.io import write_json
from tinysr.evaluation.split_camera import capture, relative_path, verified_review
from tinysr.models.face_split import regions


def settings_for(review, check, photo, roi, *, load_only=False, feature_only=False,
                 model_storage=None):
    manifest = verified_review(review)
    from tinysr.evaluation.rom_storage import selected_storage

    model_storage = selected_storage(manifest, model_storage)
    components = {
        name: {**entry, "path": "/" + relative_path(manifest, name)}
        for name, entry in manifest["components"].items()
    }
    a, b = components["features"]["output"], components["enlargement"]["input"]
    if (a["scale"], a["zero_point"]) != (b["scale"], b["zero_point"]):
        raise ValueError("The components have different feature quantization")
    if photo and (Path(photo).name != photo or any(c in photo for c in "/\\:")):
        raise ValueError("Supply only the filename inside TinyFaceSR/photos")
    grid = list(regions(128, 16, 2))
    return {
        "run_id": secrets.token_hex(8),
        "check": check,
        "load_only": bool(load_only),
        "feature_only": bool(feature_only),
        "model_storage": model_storage,
        "photo": "/TinyFaceSR/photos/" + photo if photo else None,
        "roi": list(roi),
        "components": components,
        "tiles": [
            [y0, y1, top, x0, x1, left]
            for y0, y1, top, _ in grid
            for x0, x1, left, _ in grid
        ],
    }


def script_for(settings):
    """Use one device program for load-only checks and complete camera jobs"""
    source = files("tinysr.device.openmv").joinpath("tiled_demo.py").read_text()
    if settings.get("job_channel"):
        observer = files("tinysr.device.openmv").joinpath("job_observer.py").read_text()
        source = observer + "\n" + source
    return source.replace("__SETTINGS__", repr(settings))


def heap_sections(console):
    """Keep marked heap summaries with RT1062's 16-byte GC block units made explicit"""
    sections, pending = [], None
    for line in console.splitlines():
        if line.startswith("TINYSR_HEAP_BEGIN|"):
            pending = {"phase": line.split("|", 1)[1], "text": "", "gc_block_bytes": 16}
        elif line.startswith("TINYSR_HEAP_END|"):
            if pending is not None:
                match = re.search(r"max free sz:\s*(\d+)", pending["text"])
                if match:
                    pending["max_free_blocks"] = int(match[1])
                    pending["max_free_bytes"] = int(match[1]) * 16
                sections.append(pending)
            pending = None
        elif pending is not None:
            pending["text"] = (pending["text"] + line + "\n")[:4096]
    return sections


def run(camera, review, output, check=True, photo=None, roi=(96, 56, 128), *, load_only=False):
    # refuse legacy float-output firmware before making any model allocation
    firmware = camera.version()
    if tuple(map(int, firmware.split("."))) < (5, 0, 1):
        raise RuntimeError(
            "This demo requires OpenMV firmware 5.0.1 or newer raw-output callbacks; back up the camera before updating"
        )
    settings = settings_for(review, check, photo, roi, load_only=load_only)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "status.json", {"status": "running", "firmware": firmware})
    script = script_for(settings)
    primary_error = None
    try:
        camera.stop()
        for _ in range(64):
            if not camera.text():
                break
        camera.enable_fb()
        with (output / "console_local.txt").open("w", encoding="utf-8") as console:
            result = capture(camera, script, settings["run_id"], 7200, console)
        result["heap_layout"] = heap_sections((output / "console_local.txt").read_text(encoding="utf-8"))
        write_json(output / "report.json", result)
        with ZipFile(output / "metrics_only.zip", "w", ZIP_DEFLATED) as archive:
            archive.write(output / "report.json", "report.json")
        if result["status"] != "complete":
            detail = result.get("stage", "unknown stage") + ": " + result.get("error_type", "unknown error")
            if "error_errno" in result:
                detail += ", errno " + str(result["error_errno"])
            raise RuntimeError("Camera execution failed at " + detail + "; retain the report and console")
        if not load_only and not check and hasattr(camera, "get_image"):
            image = camera.get_image(expected=(1024, 1024), timeout=60)
            image.save(output / "result.png")
        elif not load_only and not check:
            jpeg = camera.get_jpeg(expected=(1024, 1024), timeout=60)
            if jpeg is None:
                raise RuntimeError("No final framebuffer was available")
            (output / "result.jpg").write_bytes(jpeg)
        write_json(output / "status.json", {"status": "complete", "firmware": firmware})
    except BaseException as error:
        primary_error = error
        write_json(
            output / "status.json",
            {"status": "interrupted_or_failed", "firmware": firmware},
        )
        raise
    finally:
        try:
            camera.stop()
        except Exception as cleanup_error:
            if primary_error is not None:
                raise RuntimeError(
                    f"{primary_error}. Camera stop also failed: {cleanup_error}"
                ) from primary_error
            raise
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run", "load-check"))
    parser.add_argument("--review", type=Path, default=Path("work/split_int8_02"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--photo")
    parser.add_argument(
        "--roi", nargs=3, type=int, default=(96, 56, 128), metavar=("X", "Y", "SIDE")
    )
    parser.add_argument("--port")
    args = parser.parse_args()
    from tinysr.camera.protocol_camera import ProtocolCamera
    from tinysr.camera.viewer import discover_ports

    port = args.port
    if not port:
        _, candidates = discover_ports()
        if len(candidates) != 1:
            raise ValueError("Connect exactly one OpenMV camera or supply --port")
        port = next(iter(candidates))
    print("Close the viewer and IDE; the camera performs all image calculations")
    try:
        with ProtocolCamera(port) as camera:
            run(
                camera,
                args.review,
                args.output,
                args.action == "check",
                args.photo,
                args.roi,
                load_only=args.action == "load-check",
            )
    finally:
        print("Unplug and reconnect before using the resident application")


if __name__ == "__main__":
    main()
