"""Check verified installation, backup-before-removal and both firmware output paths"""

from contextlib import redirect_stdout
import gc
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import types
from zipfile import ZipFile

import numpy as np
import pytest

from tinysr.common.io import sha256
from tinysr.evaluation import split_camera as camera_check


@pytest.fixture
def reviewed(tmp_path):
    folder = tmp_path / "review"
    components = folder / "components"
    components.mkdir(parents=True)
    manifest = {"schema": "tinysr.face_split.v1", "input_side": 128, "core": 16, "margin": 2,
                "source_sha256": hashlib.sha256(b"old benchmark" * 32768).hexdigest(),
                "model_config": {"architecture": "residual", "channels": 64, "blocks": 16,
                                 "scale": 8, "input_size": 128}, "components": {}}
    for name, input_shape, output_shape in (
            ("features", [1,128,128,3], [1,128,128,64]),
            ("enlargement", [1,20,20,64], [1,160,160,3])):
        path = components / (name + ".tflite")
        path.write_bytes((name + " verified weights").encode())
        manifest["components"][name] = {
            "file": path.name, "sha256": sha256(path), "bytes": path.stat().st_size,
            "input": {"shape": input_shape, "dtype": "int8", "scale": 0.02, "zero_point": 14},
            "output": {"shape": output_shape, "dtype": "int8", "scale": 0.02, "zero_point": 14}}
    report = {"schema": "tinysr.face_split_review.v1", "status": "passed", "input_kind": "dataset",
              "source_sha256": manifest["source_sha256"], "model_config": manifest["model_config"],
              "components": manifest["components"], "cases": []}
    for sample in (1,2):
        for kind in ("upscale_128_to_1024", "restore_2x_to_256", "restore_3x_to_256", "restore_4x_to_256"):
            report["cases"].append({"sample": sample, "test": kind, "raw_equal": True,
                                    "raw_max_absolute_error": 0, "boundary_max_absolute_error": 0,
                                    "rendered_max_absolute_error": 0})
    (folder / "report.json").write_text(json.dumps(report))
    (components / "split.json").write_text(json.dumps(manifest))
    return folder


def camera_drive(tmp_path):
    root = tmp_path / "camera"
    root.mkdir()
    (root / ".openmv_disk").write_bytes(b"")
    (root / "main.py").write_text("retain boot program")
    (root / "TinyFaceSR/photos").mkdir(parents=True)
    (root / "TinyFaceSR/photos/keep.bmp").write_bytes(b"retain photo")
    return root


def old_benchmark(root, manifest):
    path = root / ("TinyFaceSR/benchmarks/small-8x-gan-" + manifest["source_sha256"][:12] + ".tflite")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"old benchmark" * 32768)
    return path


def test_install_backups_before_releasing_the_identical_old_benchmark(reviewed, tmp_path, monkeypatch):
    manifest = camera_check.verified_review(reviewed)
    root = camera_drive(tmp_path)
    old = old_benchmark(root, manifest)
    monkeypatch.setattr(camera_check.shutil, "disk_usage", lambda path: types.SimpleNamespace(
        free=100*1024 if old.exists() else 1024*1024))
    backup = tmp_path / "backup"
    receipt = camera_check.install(reviewed, root, backup)
    assert not old.exists()
    assert sha256(backup / old.name) == manifest["source_sha256"]
    assert receipt["retired_benchmark"] is not None
    for name in camera_check.COMPONENTS:
        assert sha256(root / camera_check.relative_path(manifest,name)) == manifest["components"][name]["sha256"]
    assert (root / "main.py").read_text() == "retain boot program"
    assert (root / "TinyFaceSR/photos/keep.bmp").read_bytes() == b"retain photo"


def test_install_does_not_remove_old_model_if_backup_fails(reviewed, tmp_path, monkeypatch):
    manifest = camera_check.verified_review(reviewed)
    root = camera_drive(tmp_path)
    old = old_benchmark(root, manifest)
    monkeypatch.setattr(camera_check.shutil, "disk_usage", lambda path: types.SimpleNamespace(free=100*1024))

    def fail(*args):
        raise OSError("simulated backup failure")

    monkeypatch.setattr(camera_check, "copy_verified", fail)
    with pytest.raises(OSError):
        camera_check.install(reviewed, root, tmp_path / "backup")
    assert sha256(old) == manifest["source_sha256"]


def test_install_does_not_remove_a_different_old_model(reviewed, tmp_path, monkeypatch):
    manifest = camera_check.verified_review(reviewed)
    root = camera_drive(tmp_path)
    old = old_benchmark(root, manifest)
    old.write_bytes(b"another model")
    monkeypatch.setattr(camera_check.shutil, "disk_usage", lambda path: types.SimpleNamespace(free=0))
    with pytest.raises(OSError, match="identical"):
        camera_check.install(reviewed, root, tmp_path / "backup")
    assert old.read_bytes() == b"another model"


def test_reinstall_keeps_matching_components_and_old_benchmark_if_space_is_sufficient(reviewed, tmp_path, monkeypatch):
    manifest = camera_check.verified_review(reviewed)
    root = camera_drive(tmp_path)
    old = old_benchmark(root, manifest)
    monkeypatch.setattr(camera_check.shutil, "disk_usage", lambda path: types.SimpleNamespace(free=8*1024*1024))
    for _ in range(2):
        receipt = camera_check.install(reviewed, root, tmp_path / "backup")
        assert receipt["retired_benchmark"] is None
    assert old.exists() and not (tmp_path / "backup").exists()


@pytest.mark.parametrize("change", ["source", "component", "failed", "missing_case"])
def test_changed_or_incomplete_review_is_rejected(reviewed, change):
    report_path = reviewed / "report.json"
    report = json.loads(report_path.read_text())
    if change == "source":
        report["source_sha256"] = "changed"
    elif change == "component":
        (reviewed / "components/features.tflite").write_bytes(b"changed")
    elif change == "failed":
        report["cases"][0]["raw_equal"] = False
    else:
        report["cases"].pop()
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        camera_check.verified_review(reviewed)


def simulate_probe(monkeypatch, script, entry, path, itemsize=1, fail=False, legacy=True, native=False,
                   fail_on_call=None):
    import binascii
    import os

    calls = []

    class Native:
        def predict(self, inputs):
            return self.predict_raw(inputs)

    class Model(Native if native else object):
        def __init__(self, model_path, load_to_fb=None):
            assert model_path == path and load_to_fb is (True if legacy else None)
            self.len, self.ram = entry["bytes"], 123456
            self.input_shape, self.output_shape = [entry["input"]["shape"]], [entry["output"]["shape"]]
            self.input_dtype = self.output_dtype = ["b"]
            for key in ("input", "output"):
                setattr(self, key+"_scale", [entry[key]["scale"]])
                setattr(self, key+"_zero_point", [entry[key]["zero_point"]])

        def predict_raw(self, inputs):
            data = bytearray(int(np.prod(self.input_shape[0])))
            inputs[0](data, self.input_shape[0], "b")
            assert data[:4] == bytes((37,50,63,76))
            calls.append(1)
            if fail or len(calls) == fail_on_call:
                raise MemoryError("simulated firmware allocation failure")
            output = np.zeros(self.output_shape[0], dtype=np.int8 if itemsize == 1 else np.float32)
            return [output]

        def predict(self, inputs, callback):
            callback(self, None, self.predict_raw(inputs))

    monkeypatch.setitem(sys.modules, "ml", types.SimpleNamespace(Model=Model))
    monkeypatch.setitem(sys.modules, "ujson", json)
    monkeypatch.setitem(sys.modules, "uhashlib", hashlib)
    monkeypatch.setitem(sys.modules, "ubinascii", binascii)
    monkeypatch.setattr(gc, "mem_free", lambda: 1000000, raising=False)
    monkeypatch.setattr(gc, "mem_alloc", lambda: 1000, raising=False)
    monkeypatch.setattr(time, "ticks_ms", lambda: int(time.monotonic()*1000), raising=False)
    monkeypatch.setattr(time, "ticks_diff", lambda a,b: a-b, raising=False)
    monkeypatch.setattr(sys, "print_exception", lambda error: print(type(error).__name__), raising=False)
    monkeypatch.setattr(os, "statvfs", lambda path: (4096,4096,1024,512,512,0,0,0,0,255), raising=False)
    namespace = {}
    log = io.StringIO()
    with redirect_stdout(log):
        exec(compile(script,"<temporary-camera-probe>","exec"), namespace)
    return namespace["report"], log.getvalue(), calls


@pytest.mark.parametrize("name", camera_check.COMPONENTS)
@pytest.mark.parametrize("itemsize", [1,4])
@pytest.mark.parametrize("legacy", [True,False])
def test_temporary_probe_measures_both_real_callback_representations(reviewed, tmp_path, monkeypatch, name, itemsize, legacy):
    manifest = camera_check.verified_review(reviewed)
    model = reviewed / "components" / manifest["components"][name]["file"]
    script = camera_check.probe_script(manifest,name,"probe-id",1,legacy)
    script = script.replace(repr("/"+camera_check.relative_path(manifest,name)),repr(str(model)))
    report, log, calls = simulate_probe(monkeypatch,script,manifest["components"][name],str(model),itemsize,legacy=legacy)
    assert report["status"] == "complete" and calls == [1]
    assert report["callback_output_itemsize"] == itemsize
    assert report["raw_integer_callback_observed"] is (itemsize == 1)
    assert report["callback_visible_output_bytes"] == np.prod(manifest["components"][name]["output"]["shape"])*itemsize
    assert report["reported_tensor_arena_bytes"] == 123456
    assert report["image_quality_measured"] is False
    assert "TINYSR_SPLIT_REPORT|" in log


def test_probe_retains_load_measurements_when_output_allocation_fails(reviewed, monkeypatch):
    manifest = camera_check.verified_review(reviewed)
    name = "features"
    model = reviewed / "components/features.tflite"
    script = camera_check.probe_script(manifest,name,"probe-id",1)
    script = script.replace(repr("/"+camera_check.relative_path(manifest,name)),repr(str(model)))
    report, _, _ = simulate_probe(monkeypatch,script,manifest["components"][name],str(model),fail=True)
    assert report["status"] == "failed" and report["stage"] == "predicting"
    assert report["error_type"] == "MemoryError" and report["reported_tensor_arena_bytes"] == 123456


@pytest.mark.parametrize("itemsize", [1, 4])
def test_compact_reference_emits_one_small_complete_report(reviewed, monkeypatch, itemsize):
    manifest = camera_check.verified_review(reviewed)
    path = reviewed / "components/enlargement.tflite"
    script = camera_check.probe_script(manifest, "enlargement", "compact-test", 1)
    script = script.replace("'legacy_load_to_fb': True",
                            "'compact_report': True, 'legacy_load_to_fb': True")
    script = script.replace(repr("/" + camera_check.relative_path(manifest, "enlargement")),
                            repr(str(path)))
    report, log, calls = simulate_probe(monkeypatch, script,
                                      manifest["components"]["enlargement"], str(path), itemsize=itemsize)
    assert calls == [1] and report["status"] == "complete"
    assert report["callback_output_itemsize"] == itemsize
    assert "stages" not in report and "output_samples_int8" not in report
    assert "TINYSR_SPLIT_PARTIAL|" not in log
    lines = [line for line in log.splitlines() if line.startswith("TINYSR_SPLIT_REPORT|")]
    assert len(lines) == 1 and len(lines[0].encode()) < 1200
    assert json.loads(lines[0].split("|", 1)[1]) == report


def test_capture_handles_fragmented_reports_without_accepting_another_run_id():
    class Camera:
        def execute(self, script):
            self.parts = iter(['TINYSR_SPLIT_REPORT|{"run_id":"old"}\n',
                               'TINYSR_SPLIT_RE', 'PORT|{"run_id":"new","status":"complete"}\n'])

        def text(self):
            return next(self.parts, "")

    report = camera_check.capture(Camera(),"temporary script","new",1,io.StringIO())
    assert report == {"status": "complete"}


def test_reboot_retains_only_matching_completed_predictions():
    partial = {"run_id": "new", "status": "running", "component": "enlargement",
               "predict_with_input_fill_ms": [7863, 7864], "successful_predictions": 2}
    log = ('TINYSR_SPLIT_PARTIAL|{"run_id":"old","status":"running"}\n'
           + "TINYSR_SPLIT_PARTIAL|" + json.dumps(partial) + "\n"
           + "MPY: soft reboot\nOpenMV\n")

    class Camera:
        def execute(self, script):
            self.parts = iter(log[i:i+7] for i in range(0, len(log), 7))

        def text(self):
            # reading beyond the reboot would reproduce the old unnecessary wait
            return next(self.parts)

    progress = []
    with pytest.raises(camera_check.ProbeInterruptedError) as failure:
        camera_check.capture(Camera(), "script", "new", 1, io.StringIO(), progress.append)
    assert len(progress) == 1 and "run_id" not in progress[0]
    assert failure.value.report["predict_with_input_fill_ms"] == [7863, 7864]
    assert failure.value.report["status"] == "failed"
    assert failure.value.report["error_type"] == "CameraReboot"
    assert failure.value.report["final_report_received"] is False


def test_final_report_before_reboot_is_accepted_even_in_one_console_fragment():
    class Camera:
        def execute(self, script):
            pass

        def text(self):
            return ('TINYSR_SPLIT_REPORT|{"run_id":"new","status":"complete"}\n'
                    'MPY: soft reboot\n')

    assert camera_check.capture(Camera(), "script", "new", 1, io.StringIO()) == {
        "status": "complete"}


def test_reboot_without_partial_report_fails_promptly():
    class Camera:
        def execute(self, script):
            self.parts = iter(["MPY: soft ", "reboot\n"])

        def text(self):
            return next(self.parts)

    with pytest.raises(camera_check.ProbeInterruptedError) as failure:
        camera_check.capture(Camera(), "script", "new", 1, io.StringIO())
    assert failure.value.report["error_type"] == "CameraReboot"
    assert "successful_predictions" not in failure.value.report


def test_probe_publishes_each_success_before_next_prediction(reviewed, monkeypatch):
    manifest = camera_check.verified_review(reviewed)
    path = reviewed / "components/enlargement.tflite"
    script = camera_check.probe_script(manifest, "enlargement", "repeat-test", 3)
    script = script.replace(repr("/" + camera_check.relative_path(manifest, "enlargement")),
                            repr(str(path)))
    report, log, calls = simulate_probe(monkeypatch, script,
                                      manifest["components"]["enlargement"], str(path))
    partial = [json.loads(line.split("|", 1)[1]) for line in log.splitlines()
               if line.startswith("TINYSR_SPLIT_PARTIAL|")]
    assert report["status"] == "complete" and len(calls) == 3
    assert [p["successful_predictions"] for p in partial] == [1, 2, 3]
    assert [len(p["predict_excluding_input_fill_ms"]) for p in partial] == [1, 2, 3]
    assert log.index("TINYSR_SPLIT_PARTIAL|") < log.index("predicting enlargement 2")


def test_failed_later_prediction_is_not_reported_as_running(reviewed, monkeypatch):
    manifest = camera_check.verified_review(reviewed)
    path = reviewed / "components/enlargement.tflite"
    script = camera_check.probe_script(manifest, "enlargement", "repeat-test", 3)
    script = script.replace(repr("/" + camera_check.relative_path(manifest, "enlargement")),
                            repr(str(path)))
    report, _, calls = simulate_probe(monkeypatch, script,
                                     manifest["components"]["enlargement"], str(path),
                                     fail_on_call=3)
    assert len(calls) == 3 and report["status"] == "failed"
    assert report["successful_predictions"] == 2
    assert len(report["predict_excluding_input_fill_ms"]) == 2
    assert report["error_type"] == "MemoryError"


def test_unhandled_camera_traceback_is_reported_without_waiting_for_timeout():
    class Camera:
        def execute(self, script):
            pass

        def text(self):
            return "Traceback (most recent call last)\nImportError\n"

    with pytest.raises(RuntimeError, match="before its report"):
        camera_check.capture(Camera(),"temporary script","new",1,io.StringIO())


def test_measure_retains_a_failed_component_and_still_checks_the_other(reviewed, tmp_path, monkeypatch):
    class Camera:
        def version(self):
            return "4.5.9"

        def stop(self):
            pass

        def text(self):
            return ""

    def capture(camera, script, run_id, timeout, console):
        name = "features" if "'component': 'features'" in script else "enlargement"
        return {"component": name, "status": "failed" if name == "features" else "complete"}

    monkeypatch.setattr(camera_check,"capture",capture)
    output = tmp_path / "measure"
    with pytest.raises(RuntimeError,match="component failed"):
        camera_check.measure(reviewed,output,Camera())
    with ZipFile(output / "metrics_only.zip") as archive:
        assert archive.namelist() == ["report.json"]
        report = json.loads(archive.read("report.json"))
    assert set(report["components"]) == set(camera_check.COMPONENTS)
    assert report["status"] == "component_failed" and report["full_pipeline_measured"] is False
    assert str(tmp_path) not in json.dumps(report)


def test_measure_executes_both_generated_programs_through_fragmented_console_reading(reviewed, tmp_path, monkeypatch):
    import builtins

    manifest = camera_check.verified_review(reviewed)
    original_open = builtins.open
    paths = {"/"+camera_check.relative_path(manifest,name): reviewed/"components"/manifest["components"][name]["file"]
             for name in camera_check.COMPONENTS}

    def routed_open(path, mode="r", *args, **kwargs):
        if str(path) in paths:
            assert mode == "rb"
            return original_open(paths[str(path)],mode,*args,**kwargs)
        return original_open(path,mode,*args,**kwargs)

    monkeypatch.setattr(builtins,"open",routed_open)

    class Camera:
        def version(self):
            return "4.5.9"

        def stop(self):
            self.parts = iter(())

        def execute(self, script):
            name = "features" if "'component': 'features'" in script else "enlargement"
            _, log, calls = simulate_probe(monkeypatch,script,manifest["components"][name],
                                            "/"+camera_check.relative_path(manifest,name),itemsize=4)
            assert calls == [1]
            self.parts = iter(log[i:i+51] for i in range(0,len(log),51))

        def text(self):
            return next(self.parts,"")

    report = camera_check.measure(reviewed,tmp_path/"measure",Camera(),timeout=5)
    assert report["status"] == "complete"
    assert all(row["weights_verified"] for row in report["components"].values())
    assert all(row["callback_output_itemsize"] == 4 for row in report["components"].values())
    assert report["components"]["features"]["callback_visible_output_bytes"] == 4194304
    assert report["components"]["enlargement"]["callback_visible_output_bytes"] == 307200
