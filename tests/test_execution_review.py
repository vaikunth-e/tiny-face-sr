"""Check profile slicing preserves original outputs and camera probes fail safely"""

import numpy as np
from test_face_split import fixture_model
from test_split_camera import reviewed as reviewed  # noqa: PLC0414 -- expose the shared pytest fixture
from test_split_camera import simulate_probe
from tinysr.conversion.face_split import pack, separate
from tinysr.evaluation.execution_review import profile_models
from tinysr.evaluation.split_camera import probe_script
from tinysr.models.runtime import interpreter


def test_output_channel_profiles_preserve_all_inputs_and_selected_outputs(tmp_path):
    path = tmp_path / "whole.tflite"
    fixture_model(path)
    _, head = separate(path.read_bytes(), 4)
    cases = profile_models(pack(head), 4, side=3, group=2)
    rng = np.random.default_rng(91)
    for stage in range(4):
        full_name = next(
            k
            for k, v in cases.items()
            if v[1]["stage"] == stage + 1
            and v[1]["selected_filters"] == v[1]["original_filters"]
        )
        p = tmp_path / f"full-stage-{stage}.tflite"
        p.write_bytes(cases[full_name][0])
        runtime = interpreter(p)
        value = rng.integers(
            -128, 128, tuple(runtime.get_input_details()[0]["shape"]), dtype=np.int8
        )
        runtime.set_tensor(runtime.get_input_details()[0]["index"], value)
        runtime.invoke()
        expected = runtime.get_tensor(runtime.get_output_details()[0]["index"])
        for raw, entry in cases.values():
            if entry["stage"] != stage + 1:
                continue
            p = (
                tmp_path
                / f"group-stage-{stage}-filters-{entry['selected_filters']}.tflite"
            )
            p.write_bytes(raw)
            subset = interpreter(p)
            subset.set_tensor(subset.get_input_details()[0]["index"], value)
            subset.invoke()
            actual = subset.get_tensor(subset.get_output_details()[0]["index"])
            np.testing.assert_array_equal(
                actual, expected[:, :, :, : entry["selected_filters"]]
            )
            assert entry["input_channels_retained"] == 4


def test_unavailable_internal_interface_is_reported_without_writing_device_files(
    reviewed, monkeypatch
):
    from tinysr.evaluation.split_camera import verified_review

    manifest = verified_review(reviewed)
    name = "enlargement"
    path = reviewed / "components/enlargement.tflite"
    script = probe_script(manifest, name, "native-test", 1)
    script = script.replace(
        "'legacy_load_to_fb': True",
        "'binding_mode': 'native_base', 'legacy_load_to_fb': True",
    )
    script = script.replace(
        repr(
            "/"
            + __import__(
                "tinysr.evaluation.split_camera", fromlist=["relative_path"]
            ).relative_path(manifest, name)
        ),
        repr(str(path)),
    )
    report, _, calls = simulate_probe(
        monkeypatch, script, manifest["components"][name], str(path), itemsize=4
    )
    assert report["status"] == "failed"
    assert report["error_type"] == "NotImplementedError"
    assert not calls


def test_native_return_and_conversion_are_measured_separately(reviewed, monkeypatch):
    import sys
    import types

    from tinysr.evaluation.split_camera import relative_path, verified_review

    manifest = verified_review(reviewed)
    name = "enlargement"
    path = reviewed / "components/enlargement.tflite"
    script = probe_script(manifest, name, "native-test", 1)
    script = script.replace(
        "'legacy_load_to_fb': True",
        "'binding_mode': 'native_base', 'sample_output': True, 'conversion_probe': True, 'legacy_load_to_fb': True",
    )
    script = script.replace(repr("/" + relative_path(manifest, name)), repr(str(path)))
    monkeypatch.setitem(
        sys.modules,
        "ulab",
        types.SimpleNamespace(
            numpy=types.SimpleNamespace(array=np.array, float=np.float32)
        ),
    )
    report, _, calls = simulate_probe(
        monkeypatch,
        script,
        manifest["components"][name],
        str(path),
        itemsize=1,
        native=True,
    )
    assert report["status"] == "complete" and calls == [1]
    assert report["output_delivery"] == "native_return"
    assert report["raw_integer_output_observed"]
    assert "float_copy_ms" in report and "dequantization_arithmetic_ms" in report
    assert len(report["output_samples_int8"]) == 64
    assert len(report["output_ready_excluding_input_fill_ms"]) == 1


def test_profile_cleanup_preserves_unrelated_files_and_refuses_changed_bytes(tmp_path):
    import pytest
    from tinysr.common.io import sha256, write_json
    from tinysr.evaluation.execution_review import clean

    profiles = tmp_path / "profiles"
    profiles.mkdir()
    root = tmp_path / "camera"
    root.mkdir()
    (root / ".openmv_disk").touch()
    (root / "main.py").write_text("unchanged app")
    path = profiles / "conv1-s8-out16.tflite"
    path.write_bytes(b"profile")
    manifest = {
        "schema": "tinysr.execution_profiles.v1",
        "source_sha256": "a" * 64,
        "components": {
            "conv1-s8-out16": {
                "file": path.name,
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
        },
    }
    write_json(profiles / "profiles.json", manifest)
    from tinysr.evaluation.split_camera import relative_path

    target = root / relative_path(manifest, "conv1-s8-out16")
    target.parent.mkdir(parents=True)
    target.write_bytes(b"changed")
    with pytest.raises(ValueError, match="nothing removed"):
        clean(profiles, root)
    assert target.read_bytes() == b"changed"
    target.write_bytes(b"profile")
    clean(profiles, root)
    assert not target.exists() and (root / "main.py").read_text() == "unchanged app"


def test_measure_runs_original_probes_and_retains_optional_limits(
    reviewed, tmp_path, monkeypatch
):
    import builtins

    from tinysr.evaluation.execution_review import measure
    from tinysr.evaluation.split_camera import relative_path, verified_review

    manifest = verified_review(reviewed)
    original_open = builtins.open
    mapping = {
        "/" + relative_path(manifest, n): reviewed / "components" / e["file"]
        for n, e in manifest["components"].items()
    }

    def routed(path, mode="r", *args, **kwargs):
        return original_open(mapping.get(str(path), path), mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", routed)

    class Camera:
        def version(self):
            return "4.5.9"

        def stop(self):
            self.parts = iter(())

        def text(self):
            return next(self.parts, "")

        def execute(self, script):
            name = "features" if "'component': 'features'" in script else "enlargement"
            _report, log, _calls = simulate_probe(
                monkeypatch,
                script,
                manifest["components"][name],
                "/" + relative_path(manifest, name),
                itemsize=4,
            )
            self.parts = iter(log[i : i + 39] for i in range(0, len(log), 39))

    result = measure(reviewed, None, tmp_path / "result", Camera(), repeats=1)
    assert result["status"] == "diagnostics_complete_with_limits"
    assert result["required_failures"] == []
    assert result["cases"]["enlargement-wrapped"]["status"] == "complete"
    assert result["cases"]["features-native"]["error_type"] == "NotImplementedError"


def test_profile_comparison_never_overwrites_a_loaded_model(tmp_path, monkeypatch):
    from pathlib import Path

    loaded, handles = set(), []
    original_write, original_interpreter = Path.write_bytes, interpreter

    def windows_like_write(path, data):
        if path.resolve() in loaded:
            raise OSError(22, "model is still memory-mapped")
        return original_write(path, data)

    def keep_mapped(path):
        runtime = original_interpreter(path)
        loaded.add(Path(path).resolve())
        handles.append(runtime)
        return runtime

    # retain every interpreter and enforce the Windows restriction on all platforms
    monkeypatch.setattr(Path, "write_bytes", windows_like_write)
    monkeypatch.setitem(globals(), "interpreter", keep_mapped)
    test_output_channel_profiles_preserve_all_inputs_and_selected_outputs(tmp_path)
    assert len(loaded) == len(handles) == 11
