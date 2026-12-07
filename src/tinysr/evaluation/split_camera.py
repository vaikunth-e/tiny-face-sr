"""Install verified split components and measure them separately on the camera"""

import argparse
from importlib.resources import files
import json
import os
from pathlib import Path
import secrets
import shutil
import time
from zipfile import ZipFile, ZIP_DEFLATED

from tinysr.common.io import sha256

COMPONENTS = ("features", "enlargement")
RESERVE = 256 * 1024
SCHEMA = "tinysr.split_camera.v1"


def verified_review(folder):
    """Require the completed trained-export comparison and unchanged component bytes"""
    folder = Path(folder)
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    manifest = json.loads((folder / "components/split.json").read_text(encoding="utf-8"))
    if (report.get("schema") != "tinysr.face_split_review.v1" or report.get("status") != "passed"
            or report.get("input_kind") != "dataset" or len(report.get("cases", [])) < 8):
        raise ValueError("Expected a passed dataset review containing at least eight cases")
    if (manifest.get("schema") != "tinysr.face_split.v1"
            or report["source_sha256"] != manifest["source_sha256"]
            or report["model_config"] != manifest["model_config"]
            or report["components"] != manifest["components"]):
        raise ValueError("Review and component manifest describe different exports")
    config = manifest["model_config"]
    expected = {"architecture": "residual", "channels": 64, "blocks": 16,
                "scale": 8, "input_size": 128}
    if config != expected or manifest["input_side"] != 128 or manifest["core"] != 16 or manifest["margin"] != 2:
        raise ValueError("This camera check expects the verified C64/B16 components at 128/20 pixels")
    required = {"upscale_128_to_1024", "restore_2x_to_256", "restore_3x_to_256", "restore_4x_to_256"}
    grouped = {}
    for case in report["cases"]:
        grouped.setdefault(case["sample"], set()).add(case["test"])
        if not case["raw_equal"] or any(case[key] != 0 for key in (
                "raw_max_absolute_error", "boundary_max_absolute_error", "rendered_max_absolute_error")):
            raise ValueError("The review has integer or rendered-image disagreements")
    if len(grouped) < 2 or any(not required <= tests for tests in grouped.values()):
        raise ValueError("Expected all four agreed cases for at least two dataset faces")
    for name in COMPONENTS:
        entry = manifest["components"][name]
        if Path(entry["file"]).name != entry["file"]:
            raise ValueError("Component must be a file inside its component directory")
        path = folder / "components" / entry["file"]
        if path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            raise ValueError("Component differs from the completed dataset review")
    return manifest


def relative_path(manifest, name):
    """Keep test components outside the resident app's model selection"""
    return "TinyFaceSR/benchmarks/split-" + manifest["source_sha256"][:12] + "-" + name + ".tflite"


def copy_verified(source, destination, expected_hash):
    """Flush and verify a new copy before publishing its final filename"""
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha256(destination) != expected_hash:
            raise FileExistsError("Existing file has different contents: " + str(destination))
        return
    partial = destination.with_suffix(destination.suffix + ".partial")
    with source.open("rb") as origin, partial.open("xb") as target:
        shutil.copyfileobj(origin, target, 64 * 1024)
        target.flush()
        os.fsync(target.fileno())
    if sha256(partial) != expected_hash:
        raise ValueError("Copy verification failed; retain the partial file")
    partial.replace(destination)


def install(review, root, backup):
    """Retire only the identical old benchmark when space is needed, after a verified PC backup"""
    review, root, backup = Path(review), Path(root), Path(backup)
    if not (root / ".openmv_disk").is_file():
        raise ValueError("Choose the OPENMV drive containing .openmv_disk")
    manifest = verified_review(review)
    pending = []
    for name in COMPONENTS:
        entry = manifest["components"][name]
        destination = root / relative_path(manifest, name)
        if destination.exists():
            if sha256(destination) != entry["sha256"]:
                raise ValueError("Installed component differs from this review")
        else:
            if destination.with_suffix(destination.suffix + ".partial").exists():
                raise FileExistsError("Retain the incomplete component copy before retrying")
            pending.append((name, destination))
    required = sum(manifest["components"][name]["bytes"] + 4096 for name, _ in pending) + RESERVE
    retired = None
    if shutil.disk_usage(root).free < required:
        old = root / ("TinyFaceSR/benchmarks/small-8x-gan-" + manifest["source_sha256"][:12] + ".tflite")
        if not old.is_file() or sha256(old) != manifest["source_sha256"]:
            raise OSError("Not enough camera space, and no identical old benchmark is available to back up")
        if shutil.disk_usage(root).free + old.stat().st_size < required:
            raise OSError("Even retiring the old benchmark would leave insufficient camera space")
        saved = backup / old.name
        copy_verified(old, saved, manifest["source_sha256"])
        # verify both copies immediately before releasing the old test file's storage
        if sha256(saved) != sha256(old):
            raise ValueError("Old benchmark backup verification failed")
        old.unlink()
        retired = {"camera_relative_file": str(old.relative_to(root)), "pc_backup": str(saved.resolve())}
        print("Backed up and retired the identical old benchmark:", saved, flush=True)
    for name, destination in pending:
        entry = manifest["components"][name]
        copy_verified(review / "components" / entry["file"], destination, entry["sha256"])
        print("Installed and verified:", destination, flush=True)
    for name in COMPONENTS:
        if sha256(root / relative_path(manifest, name)) != manifest["components"][name]["sha256"]:
            raise ValueError("Installed model verification failed")
    return {"source_sha256": manifest["source_sha256"], "retired_benchmark": retired,
            "component_files": [relative_path(manifest, name) for name in COMPONENTS],
            "filesystem_free_bytes_after_install": shutil.disk_usage(root).free}


def probe_script(manifest, name, run_id, repeats, legacy_load_to_fb=True):
    """Embed only verified model metadata into the temporary camera program"""
    entry = manifest["components"][name]
    settings = {"run_id": run_id, "component": name, "path": "/" + relative_path(manifest, name),
                "sha256": entry["sha256"], "bytes": entry["bytes"],
                "input": entry["input"], "output": entry["output"], "repeats": repeats,
                "legacy_load_to_fb": legacy_load_to_fb}
    source = files("tinysr.device.openmv").joinpath("split_probe.py").read_text(encoding="utf-8")
    return source.replace("__SETTINGS__", repr(settings))


class ProbeInterruptedError(RuntimeError):
    """Retain the latest completed predictions when a temporary probe reboots"""

    def __init__(self, partial=None):
        super().__init__("Camera rebooted before its final report; reconnect before retrying")
        self.report = dict(partial or {})
        self.report["status"] = "failed"
        self.report["error_type"] = "CameraReboot"
        self.report["final_report_received"] = False


def capture(camera, script, run_id, timeout, console, on_progress=None):
    """Keep completed timings and stop promptly if the camera reboots without a report"""
    camera.execute(script)
    pending = ""
    recent, handled_error, partial = "", False, None
    started = last_notice = time.monotonic()
    while time.monotonic() - started < timeout:
        part = camera.text()
        if part:
            console.write(part)
            console.flush()
            print(part, end="", flush=True)
            pending += part
            recent = (recent + part)[-512:]
            handled_error = handled_error or "TINYSR_SPLIT_ERROR|" in recent
            while "\n" in pending:
                line, pending = pending.split("\n", 1)
                if line.startswith(("TINYSR_SPLIT_PARTIAL|", "TINYSR_SPLIT_REPORT|")):
                    result = json.loads(line.split("|", 1)[1])
                    if result.get("run_id") == run_id:
                        result.pop("run_id")
                        if line.startswith("TINYSR_SPLIT_REPORT|"):
                            return result
                        partial = result
                        if on_progress is not None:
                            on_progress(result)
            # consume a valid final report before considering any following reboot text
            if "MPY: soft reboot" in recent:
                raise ProbeInterruptedError(partial)
            if "Traceback (most recent call last)" in recent and not handled_error:
                raise RuntimeError("Camera program failed before its report; see console_local.txt")
        else:
            time.sleep(0.05)
        if time.monotonic() - last_notice >= 15:
            print("Waiting for camera; elapsed", int(time.monotonic() - started), "seconds", flush=True)
            last_notice = time.monotonic()
    raise TimeoutError("Camera component did not finish before the communication timeout")


def measure(review, output, camera, timeout=1800, repeats=1):
    """Measure components sequentially without claiming a complete photo pipeline peak"""
    if repeats < 1 or repeats > 5:
        raise ValueError("Choose one to five predictions per component")
    manifest = verified_review(review)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    firmware = camera.version()
    legacy_load_to_fb = int(firmware.split(".",1)[0]) < 5
    report = {"schema": SCHEMA, "execution": "physical_camera_separate_synthetic_components",
              "source_sha256": manifest["source_sha256"], "status": "running",
              "full_pipeline_measured": False, "image_quality_measured": False,
              "feature_cache_retained": False, "firmware": firmware, "components": {}}

    def save():
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        with ZipFile(output / "metrics_only.zip", "w", ZIP_DEFLATED) as archive:
            archive.write(output / "report.json", "report.json")

    save()
    try:
        with (output / "console_local.txt").open("w", encoding="utf-8") as console:
            for name in COMPONENTS:
                camera.stop()
                for _ in range(64):
                    if not camera.text():
                        break
                run_id = secrets.token_hex(8)
                print("Measuring camera component:", name, flush=True)
                script = probe_script(manifest, name, run_id, repeats, legacy_load_to_fb)
                try:
                    result = capture(camera, script, run_id, timeout, console)
                except ProbeInterruptedError as error:
                    report["components"][name] = {"component": name, **error.report}
                    save()
                    raise
                if result.get("component") != name:
                    raise ValueError("Camera report belongs to a different component")
                report["components"][name] = result
                save()
        report["status"] = "complete" if all(row["status"] == "complete" for row in report["components"].values()) else "component_failed"
    except BaseException:
        report["status"] = "interrupted_or_failed"
        save()
        raise
    save()
    print("Camera measurements:", output / "metrics_only.zip", flush=True)
    if report["status"] != "complete":
        raise RuntimeError("A component failed; its measurements are retained in metrics_only.zip")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("install", "measure"))
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--backup", type=Path, default=Path("work/split_camera_backups"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--port")
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if args.action == "install" and args.root is None:
        parser.error("Installation requires the OPENMV drive root")
    if args.action == "measure" and args.output is None:
        parser.error("Measurement requires a new output directory")
    verified_review(args.review)
    from tinysr.camera.usbdbg import OpenMV
    from tinysr.camera.viewer import discover_ports

    port = args.port
    if port is None:
        _, candidates = discover_ports()
        if len(candidates) != 1:
            raise ValueError("Expected one recognized OpenMV serial port")
        port = next(iter(candidates))
    print("Close the viewer and OpenMV IDE; this temporarily stops the resident app", flush=True)
    try:
        with OpenMV(port) as camera:
            camera.stop()
            if args.action == "install":
                receipt = install(args.review, args.root, args.backup)
                args.backup.mkdir(parents=True, exist_ok=True)
                (args.backup / "installation.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
            else:
                measure(args.review, args.output, camera, args.timeout, args.repeats)
    finally:
        print("Unplug and reconnect the camera before its next use", flush=True)


if __name__ == "__main__":
    main()
