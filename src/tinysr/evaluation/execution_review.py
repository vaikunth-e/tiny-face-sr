"""Profile original convolution shapes and output handling before a native camera port"""

import argparse
import json
import re
import secrets
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from tinysr.common.io import sha256, write_json
from tinysr.conversion.face_split import (
    component,
    fixed_shape,
    pack,
    tensor_description,
    unpack,
)
from tinysr.evaluation.split_camera import (
    RESERVE,
    ProbeInterruptedError,
    capture,
    copy_verified,
    probe_script,
    relative_path,
    verified_review,
)
from tinysr.models.runtime import interpreter


def profile_models(raw, channels, side=8, group=16):
    """Keep original quantization and optionally select output filters without dropping input channels"""
    model = unpack(raw)
    cases = {}
    for stage, operator in enumerate(model.subgraphs[0].operators[::2]):
        for count in dict.fromkeys(
            (int(model.subgraphs[0].tensors[int(operator.outputs[0])].shape[-1]), group)
        ):
            filters = int(
                model.subgraphs[0].tensors[int(operator.outputs[0])].shape[-1]
            )
            if count > filters or (stage == 3 and count != filters):
                continue
            part = component(
                model, [stage * 2], int(operator.inputs[0]), int(operator.outputs[0])
            )
            graph = part.subgraphs[0]
            op = graph.operators[0]
            if count != filters:
                for index, width in (
                    (int(op.inputs[1]), 9 * channels),
                    (int(op.inputs[2]), 4),
                ):
                    tensor = graph.tensors[index]
                    part.buffers[tensor.buffer].data = (
                        part.buffers[tensor.buffer].data[: count * width].copy()
                    )
                    tensor.shape[0] = count
                    for field in ("scale", "zeroPoint", "min", "max"):
                        values = getattr(tensor.quantization, field)
                        if values is not None and len(values) > 1:
                            setattr(tensor.quantization, field, values[:count].copy())
            length = side * 2**stage
            part = fixed_shape(part, [1, length, length, channels])
            name = f"conv{stage + 1}-s{side}-out{count}"
            cases[name] = (
                pack(part),
                {
                    "stage": stage + 1,
                    "selected_filters": count,
                    "original_filters": filters,
                    "input_channels_retained": channels,
                    "full_filter_groups": (filters + count - 1) // count,
                    "nominal_macs": length * length * count * channels * 9,
                },
            )
    return cases


def prepare(review, output):
    review, output = Path(review), Path(output)
    manifest = verified_review(review)
    if output.exists():
        raise FileExistsError("Use a new profile directory")
    raw = (
        review / "components" / manifest["components"]["enlargement"]["file"]
    ).read_bytes()
    output.mkdir(parents=True)
    result = {
        "schema": "tinysr.execution_profiles.v1",
        "source_sha256": manifest["source_sha256"],
        "components": {},
    }
    for name, (case_raw, facts) in profile_models(raw, 64).items():
        path = output / (name + ".tflite")
        path.write_bytes(case_raw)
        runtime = interpreter(path)
        result["components"][name] = {
            **facts,
            "file": path.name,
            "sha256": sha256(path),
            "bytes": len(case_raw),
            "input": tensor_description(runtime.get_input_details()[0]),
            "output": tensor_description(runtime.get_output_details()[0]),
        }
        from ai_edge_litert.interpreter import Interpreter, OpResolverType

        witnesses = {}
        for label, engine in (
            ("optimized", runtime),
            (
                "reference",
                Interpreter(
                    model_path=str(path),
                    experimental_op_resolver_type=OpResolverType.BUILTIN_REF,
                ),
            ),
        ):
            engine.allocate_tensors()
            detail = engine.get_input_details()[0]
            count = int(np.prod(detail["shape"]))
            encoded = (
                ((np.arange(count, dtype=np.int64) * 13 + 37) % 256)
                .astype(np.uint8)
                .view(np.int8)
            )
            engine.set_tensor(detail["index"], encoded.reshape(detail["shape"]))
            engine.invoke()
            values = engine.get_tensor(engine.get_output_details()[0]["index"]).reshape(
                -1
            )
            witnesses[label] = [
                int(values[i * (len(values) - 1) // 63]) for i in range(64)
            ]
        result["components"][name]["witnesses"] = witnesses
        del runtime, engine
    write_json(output / "profiles.json", result)
    print(
        "Profile files:",
        len(result["components"]),
        "total bytes:",
        sum(e["bytes"] for e in result["components"].values()),
        flush=True,
    )
    return result


def read_profiles(folder):
    folder = Path(folder)
    result = json.loads((folder / "profiles.json").read_text())
    if result["schema"] != "tinysr.execution_profiles.v1" or not re.fullmatch(
        "[0-9a-f]{64}", result["source_sha256"]
    ):
        raise ValueError("Unknown profile manifest")
    for name, entry in result["components"].items():
        if (
            not re.fullmatch(r"conv[1-4]-s8-out[0-9]+", name)
            or entry["file"] != name + ".tflite"
        ):
            raise ValueError("Unsafe profile path")
        path = folder / entry["file"]
        if sha256(path) != entry["sha256"] or path.stat().st_size != entry["bytes"]:
            raise ValueError("Profile bytes changed")
    return result


def install(profiles, root):
    import shutil

    manifest = read_profiles(profiles)
    root = Path(root)
    if not (root / ".openmv_disk").is_file():
        raise ValueError("Expected the OPENMV drive")
    needed = RESERVE
    for name, entry in manifest["components"].items():
        path = root / relative_path(manifest, name)
        if path.exists() and sha256(path) != entry["sha256"]:
            raise ValueError("An existing benchmark has different bytes")
        if not path.exists():
            needed += entry["bytes"] + 4096
    if shutil.disk_usage(root).free < needed:
        raise OSError(
            "Not enough free space for profiles and reserve; no files removed"
        )
    for name, entry in manifest["components"].items():
        copy_verified(
            Path(profiles) / entry["file"],
            root / relative_path(manifest, name),
            entry["sha256"],
        )
    print("Profiles installed and verified; unplug and reconnect before measuring")


def clean(profiles, root):
    """Remove only unchanged generated profile files after validating the complete set"""
    manifest, root = read_profiles(profiles), Path(root)
    if not (root / ".openmv_disk").is_file():
        raise ValueError("Expected the OPENMV drive")
    targets = []
    for name, entry in manifest["components"].items():
        path = root / relative_path(manifest, name)
        if path.exists():
            if sha256(path) != entry["sha256"]:
                raise ValueError("A profile file changed; nothing removed")
            targets.append((path, entry["sha256"]))
    for path, digest in targets:
        if sha256(path) != digest:
            raise ValueError("Profile changed during cleanup; retain remaining files")
        path.unlink()
    print("Removed only verified generated profile files:", len(targets))


def measure(review, profiles, output, camera, repeats=1, baseline=False):
    if baseline and repeats != 1:
        raise ValueError("The reference benchmark requires exactly one prediction")
    original = verified_review(review)
    profiles = read_profiles(profiles) if profiles else None
    if profiles and profiles["source_sha256"] != original["source_sha256"]:
        raise ValueError("Profiles and review have different source models")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    legacy = tuple(int(x) for x in camera.version().split(".")[:2]) < (5, 0)
    report = {
        "schema": "tinysr.execution_camera.v1",
        "status": "running",
        "firmware": camera.version(),
        "source_sha256": original["source_sha256"],
        "physical_camera": True,
        "image_quality_measured": False,
        "pure_kernel_timing_measured": False,
        "requested_repeats_per_loaded_model": repeats,
        "repeated_prediction_stability_verified": False,
        "measurement_scope": "single_call_reference" if baseline else "execution_suite",
        "cases": {},
    }

    def save():
        write_json(output / "report.json", report)
        with ZipFile(output / "metrics_only.zip", "w", ZIP_DEFLATED) as archive:
            archive.write(output / "report.json", "report.json")

    tasks = [("enlargement-wrapped", original, "enlargement", "wrapped", repeats)]
    if not legacy:
        tasks += [("features-wrapped", original, "features", "wrapped", 1)]
    if profiles:
        tasks += [
            (name, profiles, name, "wrapped", repeats)
            for name in profiles["components"]
        ]
    if legacy:
        # preserve supported timing results before trying an undocumented interface
        tasks += [
            ("enlargement-native", original, "enlargement", "native_base", repeats),
            ("features-native", original, "features", "native_base", 1),
        ]
    if baseline:
        tasks = tasks[:1]
    save()
    try:
        with (output / "console_local.txt").open("w") as console:
            for label, manifest, name, mode, count in tasks:
                camera.stop()
                for _ in range(64):
                    if not camera.text():
                        break
                run_id = secrets.token_hex(8)
                script = probe_script(manifest, name, run_id, count, legacy)
                script = script.replace(
                    "'legacy_load_to_fb': " + repr(legacy),
                    "'sample_output': True, 'binding_mode': "
                    + repr(mode)
                    + ", 'conversion_probe': "
                    + repr(name == "enlargement")
                    + ", 'legacy_load_to_fb': "
                    + repr(legacy),
                )
                if baseline:
                    # use only the supported wrapper and the compact reference report
                    script = script.replace(
                        "'sample_output': True", "'sample_output': False"
                    )
                    script = script.replace(
                        "'conversion_probe': True", "'conversion_probe': False"
                    )
                    script = script.replace(
                        "'legacy_load_to_fb': ",
                        "'compact_report': True, 'legacy_load_to_fb': ",
                    )
                print("Measuring:", label, flush=True)

                def retain_progress(partial, label=label, mode=mode):
                    report["cases"][label] = {**partial, "requested_binding_mode": mode}
                    save()

                try:
                    result = capture(
                        camera,
                        script,
                        run_id,
                        1800,
                        console,
                        on_progress=retain_progress,
                    )
                except ProbeInterruptedError as error:
                    report["cases"][label] = {
                        "component": name,
                        **error.report,
                        "requested_binding_mode": mode,
                    }
                    save()
                    raise
                result["requested_binding_mode"] = mode
                entry = manifest["components"][name]
                if "witnesses" in entry and "output_samples_int8" in result:
                    result["sample_matches"] = {
                        k: values == result["output_samples_int8"]
                        for k, values in entry["witnesses"].items()
                    }
                report["cases"][label] = result
                save()
        report["status"] = (
            "diagnostics_complete"
            if all(r["status"] == "complete" for r in report["cases"].values())
            else "diagnostics_complete_with_limits"
        )
    except BaseException:
        report["status"] = "interrupted"
        save()
        raise
    required_failures = [
        name
        for name, result in report["cases"].items()
        if result.get("requested_binding_mode") == "wrapped"
        and result["status"] != "complete"
    ]
    report["required_failures"] = required_failures
    if required_failures:
        report["status"] = "required_measurement_failed"
    save()
    print("Image-free report:", output / "metrics_only.zip")
    if required_failures:
        raise RuntimeError("An ordinary measurement failed; retain the report")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "install", "measure", "clean"))
    p.add_argument("--review", type=Path, default=Path("work/split_int8_02"))
    p.add_argument("--profiles", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--port")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument(
        "--suite",
        action="store_true",
        help="Run all experimental probes instead of the single-call reference",
    )
    a = p.parse_args()
    if a.action == "prepare":
        if not a.output:
            p.error("prepare requires --output")
        prepare(a.review, a.output)
        return
    if a.action in ("install", "clean") and (not a.profiles or not a.root):
        p.error("install/clean require --profiles and --root")
    if a.action == "measure" and (not a.output or not 1 <= a.repeats <= 5):
        p.error("measure requires --output and 1..5 repeats")
    from tinysr.camera.usbdbg import OpenMV
    from tinysr.camera.viewer import discover_ports

    port = a.port
    if not port:
        _, candidates = discover_ports()
        if len(candidates) != 1:
            raise ValueError("Expected exactly one OpenMV camera")
        port = next(iter(candidates))
    print("Close viewer and IDE; this temporarily stops the resident app")
    try:
        with OpenMV(port) as camera:
            camera.stop()
            if a.action in ("install", "clean"):
                (install if a.action == "install" else clean)(a.profiles, a.root)
            else:
                measure(
                    a.review,
                    a.profiles if a.suite else None,
                    a.output,
                    camera,
                    a.repeats,
                    baseline=not a.suite,
                )
    finally:
        print("Unplug and reconnect the camera before using its resident app")


if __name__ == "__main__":
    main()
