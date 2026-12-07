"""Check a camera-owned feature prediction while the host only receives events"""

import argparse
import json
import os
import re
from pathlib import Path
from time import monotonic, sleep
from zipfile import ZIP_DEFLATED, ZipFile

from tinysr.camera.job_camera import JobCamera, sdk_class
from tinysr.camera.protocol_camera import ProtocolCamera
from tinysr.camera.service import CameraClient
from tinysr.camera.tiled_viewer import restart_resident
from tinysr.camera.viewer import discover_ports
from tinysr.common.io import write_json
from tinysr.device.openmv.job_observer import MAX_JOURNAL_BYTES, PHASES
from tinysr.evaluation.split_camera import verified_review
from tinysr.evaluation.tiled_demo import script_for, settings_for

SCHEMA = "tinysr.quiet_camera_job.v1"
ROOT = Path("work/camera_job_checks")
STAGES = set(PHASES) | {"start", "locate_app", "load_photo", "convert_photo", "capture",
                       "crop_photo", "predict_features", "retain_features", "feature_check",
                       "feature_load_only"}
DEVICE_FIELDS = {
    "status", "stage", "error_type", "error_errno", "features_model_bytes",
    "features_arena_bytes", "enlargement_model_bytes", "enlargement_arena_bytes",
    "feature_ms", "input_fill_ms", "input_ready_to_callback_ms", "feature_copy_ms",
    "inference_completed", "feature_copy_survived_unload", "retained_feature_bytes",
    "heap_after_feature_unload", "heap_with_cache_and_enlargement",
    "enlargement_and_composition_ms", "tiles_completed", "event_delivery_errors",
    "led_indicator_available", "journal_error_type",
    "model_storage",
    "features_rom_mapped", "enlargement_rom_mapped",
}


def public_device(value):
    """Export only bounded numeric fields and known outcome words, never console text"""
    result = {}
    for key in DEVICE_FIELDS:
        item = value.get(key)
        numeric = type(item) in (bool, int) and abs(item) <= 10**12
        word = (type(item) is str and re.fullmatch(r"[A-Za-z_]{1,64}", item)
                and (key != "stage" or item in STAGES))
        if numeric or word:
            result[key] = item
    rows = value.get("memory_stages", [])
    result["memory_stages"] = [
        {key: row[key] for key in ("python_heap_free_bytes", "python_heap_allocated_bytes")
         if type(row.get(key)) is int and 0 <= row[key] <= 10**9}
        for row in rows[:32] if isinstance(row, dict)
    ]
    for row, exported in zip((row for row in rows[:32] if isinstance(row, dict)), result["memory_stages"]):
        stage = row.get("stage", "")
        if stage in {"before_features_load", "after_features_load", "before_feature_copy",
                     "after_feature_copy", "after_feature_unload", "before_enlargement_load",
                     "after_enlargement_load", "after_cleanup"}:
            exported["stage"] = stage
    return result


def save(output, report):
    write_json(output / "report.json", report)
    with ZipFile(output / "metrics_only.zip", "w", ZIP_DEFLATED) as archive:
        archive.write(output / "report.json", "report.json")


def proof_matches(value, manifest, model_storage=None):
    """Only a live completed feature run can unlock the full-image check"""
    device = value.get("device", {})
    return (
        value.get("schema") == SCHEMA and value.get("status") == "passed"
        and (model_storage is None or value.get("model_storage", "filesystem") == model_storage)
        and (value.get("model_storage", "filesystem") != "rom" or device.get("model_storage") == "rom")
        and (value.get("model_storage", "filesystem") != "rom" or device.get("features_rom_mapped") is True)
        and value.get("action") == "features" and value.get("firmware") == "5.0.1"
        and value.get("blocked_host_queries") == 0
        and value.get("outbound_packets_while_waiting") == 0
        and value.get("source_sha256") == manifest["source_sha256"]
        and value.get("component_hashes") == {
            key: entry["sha256"] for key, entry in manifest["components"].items()
        }
        and device.get("inference_completed") is True
        and device.get("feature_copy_survived_unload") is True
        and device.get("retained_feature_bytes") == 1048576
        and device.get("status") == "complete"
        and device.get("stage") == "feature_check"
    )


def wait_resident(port):
    """Verify the ordinary app after a job is known to have left native inference"""
    deadline = monotonic() + 12
    while True:
        try:
            with CameraClient(port) as client:
                return client.status
        except Exception:
            if monotonic() >= deadline:
                raise
            sleep(0.2)


def choose_photo(camera_root=None):
    """Read only saved filenames on the mounted camera before opening job USB"""
    if camera_root is not None:
        roots = [Path(camera_root)]
    elif hasattr(os, "listdrives"):
        roots = [Path(drive) for drive in os.listdrives()]
    elif os.name == "nt":
        roots = [Path(chr(letter) + ":/") for letter in range(ord("A"), ord("Z") + 1)]
    else:
        roots = []
    cameras = []
    for root in roots:
        try:
            if (root / ".openmv_disk").is_file():
                cameras.append(root)
        except OSError:
            continue
    if len(cameras) != 1:
        raise ValueError("Expected one mounted OPENMV drive; supply --camera-root or --photo")
    folder = cameras[0] / "TinyFaceSR/photos"
    photos = sorted(
        (path for path in folder.iterdir()
         if path.is_file() and path.suffix.lower() in (".bmp", ".jpg", ".jpeg", ".png")),
        key=lambda path: (path.suffix.lower() != ".bmp", path.name.casefold()),
    )
    if not photos:
        raise ValueError("No saved image was found in the camera's TinyFaceSR/photos folder")
    return photos[0].name


def run(review, action, output, port, *, proof=None, photo=None, roi=(96, 56, 128), camera_root=None,
        timeout=7200, factory=JobCamera, restore=restart_resident, resident=wait_resident,
        model_storage=None):
    """Execute once; close without stop/reconnect if completion is unconfirmed"""
    manifest = verified_review(review)
    from tinysr.evaluation.rom_storage import selected_storage

    model_storage = selected_storage(manifest, model_storage)
    if action not in ("features", "demo"):
        raise ValueError("Choose features or demo")
    if action == "demo" and (proof is None or not proof_matches(
            json.loads(Path(proof).read_text()), manifest, model_storage)):
        raise ValueError("A matching passed quiet feature report is required first")
    if photo is None:
        # filename discovery does not require the resident application to be running
        photo = choose_photo(camera_root)
    settings = settings_for(review, False, photo, roi, feature_only=action == "features",
                            model_storage=model_storage)
    settings["job_channel"] = "sr" + settings["run_id"][:10]
    script = script_for(settings)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    journal = "TinyFaceSR/benchmarks/job-" + settings["run_id"] + ".jsonl"
    # retain no photo names or image hashes even in the local recovery request
    write_json(output / "request_local.json", {"run_id": settings["run_id"], "journal": journal})
    report = {"schema": SCHEMA, "status": "running", "action": action,
              "model_storage": model_storage,
              "execution": "physical_camera_event_observed_job", "firmware": None,
              "source_sha256": manifest["source_sha256"],
              "component_hashes": {key: entry["sha256"] for key, entry in manifest["components"].items()},
              "inference_requested": False, "inference_run": False, "full_pipeline_measured": False,
              "image_quality_measured": False, "image_received": False,
              "resident_restored": False, "blocked_host_queries": None,
              "outbound_packets_while_waiting": None}
    save(output, report)
    camera = None
    try:
        camera = factory(port)
        firmware = camera.prepare(script, settings["job_channel"], settings["run_id"])
        report["firmware"] = ".".join(map(str, firmware))
        save(output, report)
        print("Starting camera calculation; the computer now only receives events", flush=True)
        result = camera.execute(timeout=timeout, progress=lambda line: print(line, flush=True))
        report["device"] = public_device(result)
        report["inference_run"] = result.get("inference_completed") is True
        report["blocked_host_queries"] = camera.sdk.blocked_queries
        report["outbound_packets_while_waiting"] = camera.outbound_packets_while_waiting
        # only an idle completed job may be asked for its private traceback text
        if result.get("status") == "failed" and hasattr(camera, "console"):
            try:
                (output / "console_local.txt").write_text(camera.console(), encoding="utf-8")
            except Exception as console_error:  # noqa: BLE001 -- preserve the completed camera failure report
                report["console_error_type"] = type(console_error).__name__
        report["status"] = "camera_failed"
        save(output, report)
        if result["status"] != "complete":
            raise RuntimeError("Camera failed at " + result.get("stage", "unknown stage")
                               + ": " + result.get("error_type", "unknown error"))
        if report["blocked_host_queries"] or report["outbound_packets_while_waiting"]:
            raise RuntimeError("Observation was not passive; the completed camera outcome is retained")
        if action == "features":
            candidate = dict(report, status="passed")
            if not proof_matches(candidate, manifest):
                raise RuntimeError("Feature prediction did not establish owned-copy survival")
        else:
            if result.get("tiles_completed") != 64:
                raise RuntimeError("The full camera calculation did not complete all 64 regions")
            camera.get_image().save(output / "result.png")
            report["image_received"] = True
            report["full_pipeline_measured"] = True
        report["status"] = "passed"
    except BaseException as error:
        report["error_type"] = type(error).__name__
        if camera is not None and camera.start_attempted and not camera.completed:
            report["status"] = "observation_lost"
            print("No stop or restart commands will be sent. LED color is not reliable unless "
                  "the job confirmed indicator support. The camera may still be calculating. "
                  "Allow it to finish before a cold reset, then collect the stage record.", flush=True)
        elif report["status"] == "running":
            report["status"] = "setup_failed"
        elif report.get("device", {}).get("status") == "complete":
            report["status"] = "result_failed"
        raise
    finally:
        # a timeout does not grant permission to interrupt an unknown native calculation
        safe = camera is not None and (not camera.start_attempted or camera.completed)
        if camera is not None:
            report["inference_requested"] = camera.start_attempted
            if camera.start_attempted:
                report["blocked_host_queries"] = camera.sdk.blocked_queries
                report["outbound_packets_while_waiting"] = camera.outbound_packets_while_waiting
                if "device" not in report:
                    report["inference_run"] = None
            try:
                camera.close()
            except BaseException as close_error:  # noqa: BLE001 -- preserve the original USB or interruption failure
                report["close_error_type"] = type(close_error).__name__
        if safe:
            try:
                restore(port, ProtocolCamera)
                resident(port)
                report["resident_restored"] = True
            except BaseException as recovery_error:  # noqa: BLE001 -- the pinned SDK can raise SystemExit
                report["recovery_error_type"] = type(recovery_error).__name__
                print("The completed calculation is retained, but the app needs a cold reset.", flush=True)
        save(output, report)
        print("Image-free report:", output / "metrics_only.zip", flush=True)
    print("PASS: camera feature inference and owned-copy survival" if action == "features"
          else "PASS: complete camera calculation; image saved in " + str(output / "result.png"), flush=True)
    return report


def collect(output, camera_root):
    """Read a bounded stage record only after the camera has been cold-reset"""
    output, camera_root = Path(output), Path(camera_root)
    if not (camera_root / ".openmv_disk").is_file():
        raise ValueError("Choose the mounted OPENMV drive")
    request = json.loads((output / "request_local.json").read_text())
    token = request.get("run_id", "")
    if not re.fullmatch(r"[0-9a-f]{16}", token):
        raise ValueError("Invalid recovery job identity")
    path = camera_root / "TinyFaceSR" / "benchmarks" / ("job-" + token + ".jsonl")
    if path.stat().st_size > MAX_JOURNAL_BYTES:
        raise ValueError("Camera record exceeds its permitted size")
    raw = path.read_bytes()
    entries = []
    for line in raw.splitlines(keepends=True):
        if not line.endswith(b"\n"):
            break
        try:
            value = json.loads(line)
        except (ValueError, UnicodeError):
            break
        if value.get("run_id") != token:
            raise ValueError("Camera record belongs to another job")
        entries.append(value)
    recovered = []
    final = None
    for value in entries:
        if isinstance(value.get("report"), dict):
            final = public_device(value["report"])
        elif value.get("stage") in PHASES:
            row = {"stage": value["stage"]}
            row.update({key: value[key] for key in ("elapsed_ms", "heap_free", "heap_allocated", "tile")
                        if type(value.get(key)) is int and 0 <= value[key] <= 10**12})
            recovered.append(row)
    report = json.loads((output / "report.json").read_text())
    report["recovered_stages"] = recovered
    if final is not None:
        report["recovered_device"] = final
    # retain the original observation outcome; a recovered record is not a live-link pass
    save(output, report)
    print("Last recorded camera stage:", recovered[-1]["stage"] if recovered else "none")
    print("Saved final camera outcome:", final.get("status") if final else "not recorded")
    print("Image-free report:", output / "metrics_only.zip")
    return report


def next_output():
    number = 1
    while (ROOT / f"run_{number:04d}").exists():
        number += 1
    return ROOT / f"run_{number:04d}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("features", "demo", "collect"))
    parser.add_argument("--review", type=Path, default=Path("work/split_int8_02"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--port")
    parser.add_argument("--photo")
    parser.add_argument("--roi", nargs=3, type=int, default=(96, 56, 128))
    parser.add_argument("--proof", type=Path)
    parser.add_argument("--model-storage", choices=("filesystem", "rom"))
    parser.add_argument("--timeout", type=float, default=7200)
    parser.add_argument("--camera-root", type=Path)
    parser.add_argument("--after-cold-reset", action="store_true")
    args = parser.parse_args()
    if args.action == "collect":
        if not args.after_cold_reset or args.output is None or args.camera_root is None:
            parser.error("collect requires --after-cold-reset, --output and --camera-root")
        collect(args.output, args.camera_root)
        return
    # refuse incompatible SDKs before opening USB or interrupting the resident app
    sdk_class()
    if not 1 <= args.timeout <= 7200:
        parser.error("Choose an observation timeout from 1 to 7200 seconds")
    port = args.port
    if not port:
        _, candidates = discover_ports()
        if len(candidates) != 1:
            parser.error("Connect exactly one OpenMV camera, or supply --port")
        port = next(iter(candidates))
    proof = args.proof
    if args.action == "demo" and proof is None:
        manifest = verified_review(args.review)
        from tinysr.evaluation.rom_storage import selected_storage

        storage = selected_storage(manifest, args.model_storage)
        for path in sorted(ROOT.glob("run_*/report.json"), reverse=True):
            if proof_matches(json.loads(path.read_text()), manifest, storage):
                proof = path
                break
    print("Close the viewer and IDE. Do not browse or write the camera drive during this check.")
    run(args.review, args.action, args.output or next_output(), port, proof=proof,
        photo=args.photo, roi=args.roi, timeout=args.timeout, camera_root=args.camera_root,
        model_storage=args.model_storage)


if __name__ == "__main__":
    main()
