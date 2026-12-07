"""Verify decision gates, recovery limits and image-free result exports"""

import json
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from PIL import Image
from test_split_camera import reviewed as reviewed  # noqa: PLC0414 -- share the verified review fixture
from tinysr.evaluation import camera_job_check as check


def factory_for(events, *, failure=None, transfer_failure=False, outcome=None):
    class Camera:
        start_attempted = False
        completed = False
        outbound_packets_while_waiting = None

        def __init__(self, port):
            self.sdk = SimpleNamespace(blocked_queries=0)

        def prepare(self, script, channel, run_id):
            events.append("prepare")
            assert "class JobObserver" in script and "model.predict([fill_rgb]" in script
            self.run_id = run_id
            return (5, 0, 1)

        def execute(self, **_):
            events.append("execute")
            self.start_attempted = True
            if failure is not None:
                raise failure
            self.completed = True
            self.outbound_packets_while_waiting = 0
            return outcome or {"run_id": self.run_id, "status": "complete",
                "stage": "feature_check", "inference_completed": True,
                "feature_copy_survived_unload": True, "retained_feature_bytes": 1048576,
                "tiles_completed": 64}

        def close(self):
            events.append("close")

        def get_image(self):
            events.append("image")
            if transfer_failure:
                raise OSError("result transfer failed")
            return Image.new("RGB", (1024, 1024), (10, 20, 30))

    return Camera


def execute(reviewed, output, events, **kwargs):
    return check.run(reviewed, kwargs.pop("action", "features"), output, "fixture",
                     photo="private_photo_name.bmp", factory=factory_for(events, **kwargs.pop("camera", {})),
                     restore=lambda *_: events.append("restore"),
                     resident=lambda *_: events.append("hello"), **kwargs)


def test_feature_success_requires_prediction_copy_and_release_before_full_demo(reviewed, tmp_path):
    events = []
    output = tmp_path / "features"
    result = execute(reviewed, output, events)
    assert result["status"] == "passed" and result["inference_run"] is True
    assert result["resident_restored"] is True
    assert result["outbound_packets_while_waiting"] == 0
    assert events == ["prepare", "execute", "close", "restore", "hello"]
    assert not (output / "result.png").exists()
    with ZipFile(output / "metrics_only.zip") as archive:
        assert archive.namelist() == ["report.json"]
        assert b"private_photo_name" not in archive.read("report.json")
    result = execute(reviewed, tmp_path / "demo", events, action="demo", proof=output / "report.json")
    assert result["image_received"] is True and result["full_pipeline_measured"] is True
    with Image.open(tmp_path / "demo/result.png") as image:
        assert image.size == (1024, 1024) and image.getpixel((0, 0)) == (10, 20, 30)


@pytest.mark.parametrize("failure", [TimeoutError("busy"), OSError("USB lost"), KeyboardInterrupt()])
def test_unconfirmed_native_job_is_closed_without_stop_or_app_restart(reviewed, tmp_path, failure):
    events = []
    output = tmp_path / "lost"
    with pytest.raises(type(failure)):
        execute(reviewed, output, events, camera={"failure": failure})
    assert events == ["prepare", "execute", "close"]
    result = json.loads((output / "report.json").read_text())
    assert result["status"] == "observation_lost" and result["resident_restored"] is False
    assert result["inference_run"] is None and result["image_received"] is False
    assert (output / "metrics_only.zip").exists()


def test_reported_prediction_failure_is_recovered_after_terminal_event(reviewed, tmp_path):
    events = []
    output = tmp_path / "failed"
    outcome = {"status": "failed", "stage": "copy_features", "error_type": "MemoryError"}
    with pytest.raises(RuntimeError, match="copy_features: MemoryError"):
        execute(reviewed, output, events, camera={"outcome": outcome})
    assert events[-3:] == ["close", "restore", "hello"]
    result = json.loads((output / "report.json").read_text())
    assert result["status"] == "camera_failed" and result["resident_restored"] is True


def test_constructor_success_alone_cannot_unlock_full_demo(reviewed, tmp_path):
    proof = tmp_path / "constructor.json"
    proof.write_text(json.dumps({"status": "complete", "stage": "feature_load_only"}))
    events = []
    with pytest.raises(ValueError, match="feature report"):
        execute(reviewed, tmp_path / "refused", events, action="demo", proof=proof)
    assert events == [] and not (tmp_path / "refused").exists()


def test_feature_check_without_copy_survival_is_not_a_pass(reviewed, tmp_path):
    outcome = {"status": "complete", "stage": "feature_check", "inference_completed": True}
    with pytest.raises(RuntimeError, match="owned-copy"):
        execute(reviewed, tmp_path / "incomplete", [], camera={"outcome": outcome})
    result = json.loads((tmp_path / "incomplete/report.json").read_text())
    assert result["status"] == "result_failed"


def test_result_transfer_failure_does_not_erase_completed_camera_calculation(reviewed, tmp_path):
    events = []
    execute(reviewed, tmp_path / "features", events)
    output = tmp_path / "demo"
    with pytest.raises(OSError, match="transfer"):
        execute(reviewed, output, events, action="demo", proof=tmp_path / "features/report.json",
                camera={"transfer_failure": True})
    result = json.loads((output / "report.json").read_text())
    assert result["status"] == "result_failed" and result["device"]["status"] == "complete"
    assert result["image_received"] is False and result["resident_restored"] is True


def test_recovery_keeps_complete_rows_and_does_not_turn_a_lost_link_into_a_pass(reviewed, tmp_path):
    output = tmp_path / "lost"
    with pytest.raises(OSError):
        execute(reviewed, output, [], camera={"failure": OSError("USB lost")})
    request = json.loads((output / "request_local.json").read_text())
    root = tmp_path / "camera"
    root.mkdir()
    (root / ".openmv_disk").touch()
    journal = root / request["journal"]
    journal.parent.mkdir(parents=True)
    rows = [{"run_id": request["run_id"], "stage": "input_filled", "elapsed_ms": 30,
             "photo": "private_photo_name.bmp"},
            {"run_id": request["run_id"], "report": {"status": "complete", "stage": "feature_check",
             "inference_completed": True, "feature_copy_survived_unload": True,
             "photo_hash": "private image digest"}}]
    journal.write_text("".join(json.dumps(row) + "\n" for row in rows) + '{"partial":')
    result = check.collect(output, root)
    assert result["status"] == "observation_lost"
    assert result["recovered_device"]["status"] == "complete"
    assert result["recovered_stages"] == [{"stage": "input_filled", "elapsed_ms": 30}]
    assert "private" not in (output / "report.json").read_text()


def test_metrics_filter_removes_unrecognized_fields_and_console_content():
    result = check.public_device({"photo": "private.bmp", "error_message": "private path",
        "stage": "private_filename", "feature_ms": 123, "inference_completed": True,
        "memory_stages": [{"stage": "after_feature_copy", "python_heap_free_bytes": 20,
                           "image_pixels": [10, 20, 30]}]})
    assert result == {"feature_ms": 123, "inference_completed": True,
                      "memory_stages": [{"stage": "after_feature_copy", "python_heap_free_bytes": 20}]}


def test_completed_camera_failure_is_not_masked_by_a_console_timeout(reviewed, tmp_path):
    class Camera(factory_for([], outcome={"status": "failed", "stage": "copy_features",
                                         "error_type": "MemoryError"})):
        def console(self):
            raise OSError("late console timeout")
    with pytest.raises(RuntimeError, match="MemoryError"):
        check.run(reviewed, "features", tmp_path / "failed", "fixture", photo="saved.bmp",
                  factory=Camera, restore=lambda *_: None, resident=lambda *_: None)
    report = json.loads((tmp_path / "failed/report.json").read_text())
    assert report["device"]["error_type"] == "MemoryError"
    assert report["console_error_type"] == "OSError"


def test_outgoing_traffic_cannot_pass_even_when_device_calculation_completes(reviewed, tmp_path):
    class Camera(factory_for([])):
        def execute(self, **kwargs):
            result = super().execute(**kwargs)
            self.outbound_packets_while_waiting = 1
            return result
    with pytest.raises(RuntimeError, match="not passive"):
        check.run(reviewed, "features", tmp_path / "notquiet", "fixture", photo="saved.bmp",
                  factory=Camera, restore=lambda *_: None, resident=lambda *_: None)
    report = json.loads((tmp_path / "notquiet/report.json").read_text())
    assert report["device"]["inference_completed"] is True and report["status"] == "result_failed"


def test_default_photo_discovery_runs_without_contacting_a_resident_app(reviewed, tmp_path, monkeypatch):
    root = tmp_path / "camera"
    (root / "TinyFaceSR/photos").mkdir(parents=True)
    (root / ".openmv_disk").touch()
    (root / "TinyFaceSR/photos/saved.bmp").write_bytes(b"filename only; not decoded on the host")
    monkeypatch.setattr(check.os, "listdrives", lambda: [str(root)], raising=False)
    monkeypatch.setattr(check, "CameraClient", lambda *_: pytest.fail("do not depend on the resident app"))
    events = []
    result = check.run(reviewed, "features", tmp_path / "result", "fixture",
                       factory=factory_for(events), restore=lambda *_: None, resident=lambda *_: None)
    assert result["status"] == "passed" and events == ["prepare", "execute", "close"]


def test_photo_discovery_prefers_bmp_and_ignores_directories_and_nonimages(tmp_path):
    root = tmp_path / "camera"
    photos = root / "TinyFaceSR/photos"
    photos.mkdir(parents=True)
    (root / ".openmv_disk").touch()
    for name in ("a.jpg", "b.bmp", "notes.txt"):
        (photos / name).touch()
    (photos / "a.bmp").mkdir()
    assert check.choose_photo(root) == "b.bmp"


def test_missing_camera_marker_is_refused_before_usb_is_opened(reviewed, tmp_path):
    events = []
    with pytest.raises(ValueError, match="mounted OPENMV"):
        check.run(reviewed, "features", tmp_path / "result", "fixture", camera_root=tmp_path,
                  factory=factory_for(events))
    assert not events and not (tmp_path / "result").exists()


def test_multiple_camera_drives_require_an_explicit_choice(tmp_path, monkeypatch):
    roots = [tmp_path / "one", tmp_path / "two"]
    for root in roots:
        root.mkdir()
        (root / ".openmv_disk").touch()
    monkeypatch.setattr(check.os, "listdrives", lambda: list(map(str, roots)), raising=False)
    with pytest.raises(ValueError, match="one mounted"):
        check.choose_photo()
