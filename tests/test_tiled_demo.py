"""Exercise camera-owned cache lifetime, composition and PC-only result saving"""

import gc
import io
import json
import sys
import time
import types
from contextlib import redirect_stdout

import numpy as np
import pytest
from PIL import Image
from test_split_camera import reviewed as reviewed  # noqa: PLC0414 -- shared pytest fixture
from tinysr.evaluation import tiled_demo as host
from tinysr.evaluation.split_camera import verified_review


def test_plan_covers_output_once_with_original_shifted_windows(reviewed):
    settings = host.settings_for(reviewed, False, None, (96, 56, 128))
    counts = np.zeros((128, 128), dtype=np.uint8)
    assert len(settings["tiles"]) == 64
    for y0, y1, top, x0, x1, left in settings["tiles"]:
        counts[y0:y1, x0:x1] += 1
        assert 0 <= top <= 108 and 0 <= left <= 108
        assert top <= y0 < y1 <= top + 20
        assert left <= x0 < x1 <= left + 20
    assert np.all(counts == 1)


@pytest.mark.parametrize(
    "photo", ["../photo.bmp", "C:photo.bmp", "a/b.jpg", "a\\b.jpg"]
)
def test_photo_path_cannot_escape_camera_photo_folder(reviewed, photo):
    with pytest.raises(ValueError):
        host.settings_for(reviewed, False, photo, (0, 0, 128))


def test_legacy_firmware_is_refused_before_execution(reviewed, tmp_path):
    camera = types.SimpleNamespace(version=lambda: "4.5.9")
    with pytest.raises(RuntimeError, match="5.0.1"):
        host.run(camera, reviewed, tmp_path / "result")
    assert not (tmp_path / "result").exists()


@pytest.mark.parametrize(
    "check,float_output,photo,mount,failure,load_only,quiet,feature_only",
    [
        (True, False, None, "/flash", None, False, False, False),
        (False, False, None, "/flash", None, False, False, False),
        (True, True, None, "/flash", None, False, False, False),
        (False, False, "saved.bmp", "/flash", None, False, False, False),
        (False, False, "saved.bmp", "/sdcard", None, False, False, False),
        (False, False, "saved.bmp", "", None, False, False, False),
        (False, False, "missing.bmp", "/flash", "photo", False, False, False),
        (False, False, "saved.bmp", "/flash", "model", False, False, False),
        (False, False, "saved.bmp", "/flash", None, True, False, False),
        (False, False, None, "/flash", None, True, False, False),
        (False, False, "saved.bmp", "/flash", None, False, True, True),
        (False, False, "saved.bmp", "/flash", None, False, True, False),
        (False, False, "saved.bmp", "/flash", "invoke", False, True, True),
        (False, False, "saved.bmp", "/flash", "copy", False, True, True),
        (False, True, "saved.bmp", "/flash", None, False, True, True),
        (False, False, "saved.bmp", "/flash", "events", False, True, True),
    ],
)
def test_device_retains_integer_cache_unloads_features_and_composes_on_camera(
    reviewed, tmp_path, monkeypatch, check, float_output, photo, mount, failure, load_only, quiet, feature_only,
    model_storage="filesystem", rom_buffer=True
):
    settings = host.settings_for(reviewed, check, photo, (0, 0, 128),
                                 load_only=load_only, feature_only=feature_only,
                                 model_storage=model_storage)
    if quiet:
        settings["job_channel"] = "srtest"
    settings["tiles"] = settings["tiles"][:1]
    script = host.script_for(settings)
    original_open = open
    manifest = verified_review(reviewed)
    def model_path(entry):
        if model_storage == "rom":
            return "/rom/" + entry["path"].rsplit("/", 1)[1]
        return mount + entry["path"]

    mapping = {
        model_path(e): reviewed / "components" / manifest["components"][n]["file"]
        for n, e in settings["components"].items()
    }
    writes, tile_inputs, photo_paths = [], [], []

    class RomFile(bytearray):
        # emulate the ROM file buffer protocol, not the model computation or hardware allocator
        def __enter__(self):
            self.offset = 0
            return self

        def __exit__(self, *_):
            pass

        def read(self, count):
            value = bytes(self[self.offset:self.offset + count])
            self.offset += len(value)
            return value

    def camera_open(path, mode="r", *args, **kwargs):
        if str(path).endswith(".jsonl"):
            assert quiet and mode in ("w", "a")
            return original_open(tmp_path / "journal.jsonl", mode, *args, **kwargs)
        assert mode == "rb"
        if model_storage == "rom" and rom_buffer:
            return RomFile(mapping[str(path)].read_bytes())
        return original_open(mapping[str(path)], mode, *args, **kwargs)

    monkeypatch.setattr("builtins.open", camera_open)
    feature = (
        np.arange(128 * 128 * 64, dtype=np.int64)
        .astype(np.int8)
        .reshape(1, 128, 128, 64)
    )
    alive = set()

    class Model:
        def __init__(self, path):
            self.name = next(
                n for n, e in settings["components"].items() if model_path(e) == path
            )
            if self.name == "enlargement":
                assert "features" not in alive
            else:
                # arena planning must run before the additional 1 MiB cache exists
                assert namespace["cache"] is None
                if failure == "model":
                    raise ValueError("Failed to allocate tensors")
            alive.add(self.name)
            e = settings["components"][self.name]
            self.len = e["bytes"]
            self.ram = 1000
            for key in ("input", "output"):
                for field, value in (
                    ("shape", e[key]["shape"]),
                    ("dtype", "b"),
                    ("scale", e[key]["scale"]),
                    ("zero_point", e[key]["zero_point"]),
                ):
                    setattr(self, key + "_" + field, [value])

        def predict(self, inputs, callback):
            assert not load_only, "Load-only mode must never invoke the network"
            data = bytearray(int(np.prod(self.input_shape[0])))
            inputs[0](data, self.input_shape[0], "b")
            if failure == "invoke":
                raise RuntimeError("simulated native runtime failure")
            if self.name == "features":
                if not check:
                    e = settings["components"]["features"]["input"]
                    expected_rgb = bytes(
                        max(-128, min(127, int(round(c / 255.0 / e["scale"] + e["zero_point"])))) & 255
                        for c in (100, 110, 120)
                    )
                    assert data[:3] == expected_rgb
                value = feature.astype(np.float32) if float_output else feature
            else:
                tile_inputs.append(bytes(data))
                value = np.full((1, 160, 160, 3), 15, dtype=np.int8)
            return callback(self, inputs, [value])

        def __del__(self):
            alive.discard(self.name)
            if self.name == "features":
                feature.fill(0)

    class Image:
        def __init__(self, *args, **kwargs):
            self.flushed = False
            if args and isinstance(args[0], str):
                photo_paths.append(args[0])
                assert args[0] == mount + "/TinyFaceSR/photos/" + photo
                if failure == "photo":
                    raise OSError(19, "ENODEV")

        def format(self):
            return 2

        def width(self):
            return 320

        def height(self):
            return 240

        def copy(self, **kwargs):
            return Image()

        def get_pixel(self, coordinates, *, rgbtuple=None):
            # match py_image_get_pixel's fixed two-element sequence parser
            if not isinstance(coordinates, (tuple, list)):
                raise TypeError("object 'int' isn't a tuple or list")
            assert len(coordinates) == 2 and rgbtuple is True
            return (100, 110, 120)

        def draw_image(self, *args, **kwargs):
            pass

        def set_pixel(self, coordinates, rgb):
            assert isinstance(coordinates, (tuple, list)) and len(coordinates) == 2
            x, y = coordinates
            writes.append((x, y, rgb))

        def flush(self):
            self.flushed = True

    monkeypatch.setitem(sys.modules, "ml", types.SimpleNamespace(Model=Model))
    monkeypatch.setitem(sys.modules, "micropython", types.SimpleNamespace(mem_info=lambda: print("GC: max free sz: 500624")))

    def stat(path):
        if quiet and path.endswith(".jsonl"):
            raise OSError(2, "ENOENT")
        if path != mount + "/TinyFaceSR/config.json":
            raise OSError(19, "ENODEV")
        return ()

    monkeypatch.setitem(sys.modules, "os", types.SimpleNamespace(stat=stat))
    events = []
    def send_event(number, **_):
        if failure == "events" and number >= 5:
            raise RuntimeError("simulated lost USB notification")
        events.append(number)
    monkeypatch.setitem(sys.modules, "protocol", types.SimpleNamespace(
        register=lambda **kw: types.SimpleNamespace(send_event=send_event)))
    monkeypatch.setitem(
        sys.modules, "image", types.SimpleNamespace(Image=Image, RGB565=2, BICUBIC=1)
    )
    monkeypatch.setitem(
        sys.modules,
        "sensor",
        types.SimpleNamespace(
            reset=lambda: None,
            set_pixformat=lambda x: None,
            set_framesize=lambda x: None,
            skip_frames=lambda **kw: None,
            snapshot=Image,
            RGB565=2,
            QVGA=1,
        ),
    )
    monkeypatch.setattr(gc, "mem_free", lambda: 123456, raising=False)
    monkeypatch.setattr(gc, "mem_alloc", lambda: 654321, raising=False)
    monkeypatch.setattr(time, "ticks_ms", lambda: 1, raising=False)
    monkeypatch.setattr(time, "ticks_diff", lambda a, b: a - b, raising=False)

    def stop(milliseconds):
        if quiet:
            if milliseconds == 20:
                namespace["job"].write(0, b"start")
                return
            if milliseconds == 100:
                return
        raise KeyboardInterrupt

    monkeypatch.setattr(time, "sleep_ms", stop, raising=False)
    namespace = {}
    if failure == "copy":
        def fail_copy(value):
            assert isinstance(value, memoryview)
            raise MemoryError("simulated owned-copy allocation failure")
        namespace["bytearray"] = fail_copy
    with redirect_stdout(io.StringIO()), pytest.raises(KeyboardInterrupt):
        exec(compile(script, "<camera-demo>", "exec"), namespace)  # noqa: S102 -- execute the temporary device program in a simulated environment
    report = namespace["report"]
    if model_storage == "rom" and not rom_buffer:
        assert report["status"] == "failed" and report["stage"] == "load_features"
        assert report["error_type"] == "TypeError" and not alive
        return report
    if failure in ("invoke", "copy"):
        assert report["status"] == "failed"
        assert report["stage"] == ("input_filled" if failure == "invoke" else "copy_features")
        assert report["error_type"] == ("RuntimeError" if failure == "invoke" else "MemoryError")
        assert not tile_inputs and not alive
    elif failure == "model":
        assert report["status"] == "failed" and report["stage"] == "load_features"
        assert report["error_type"] == "ValueError"
        assert report["memory_stages"][0]["stage"] == "before_features_load"
        assert report["memory_stages"][-1]["stage"] == "after_cleanup"
        assert not tile_inputs and not alive
    elif failure == "photo":
        assert report["status"] == "failed"
        assert report["stage"] == "load_photo"
        assert report["error_type"] == "OSError" and report["error_errno"] == 19
        assert not tile_inputs and not alive
    elif load_only:
        assert report["status"] == "complete" and report["stage"] == "feature_load_only"
        assert not tile_inputs and not writes and namespace["cache"] is None
    elif float_output:
        assert report["status"] == "failed" and report["error_type"] == "ValueError"
        assert not tile_inputs
    elif feature_only:
        assert report["status"] == "complete" and report["stage"] == "feature_check"
        assert report["inference_completed"] is True
        assert report["feature_copy_survived_unload"] is True
        assert report["retained_feature_bytes"] == 1048576
        assert not tile_inputs and not writes and namespace["cache"] is None
    else:
        assert (
            report["status"] == "complete"
            and report["retained_feature_bytes"] == 1048576
        )
        expected = (
            np.arange(128 * 128 * 64, dtype=np.int64)
            .astype(np.int8)
            .reshape(128, 128, 64)[:20, :20]
            .tobytes()
        )
        assert tile_inputs == [expected]
        stages = [row["stage"] for row in report["memory_stages"]]
        assert stages.index("after_features_load") < stages.index("before_feature_copy")
        assert stages.index("after_feature_copy") < stages.index("after_feature_unload")
        assert report["features_arena_bytes"] == report["enlargement_arena_bytes"] == 1000
        if not check:
            assert len(writes) == 128 * 128
            assert all(rgb == (105, 115, 125) for _, _, rgb in writes)
            assert namespace["full"].flushed
        else:
            assert not writes
    assert photo_paths == ([mount + "/TinyFaceSR/photos/" + photo] if photo else [])
    if quiet:
        from tinysr.device.openmv.job_observer import TERMINAL_EVENT

        rows = [json.loads(line) for line in (tmp_path / "journal.jsonl").read_text().splitlines()]
        assert rows[-1]["report"]["status"] == report["status"]
        if failure == "events":
            assert TERMINAL_EVENT not in events and report["event_delivery_errors"] > 0
        else:
            assert events[-1] == TERMINAL_EVENT
        assert "digest" not in json.dumps(rows)
        if report["status"] == "complete":
            stages = [row.get("stage") for row in rows]
            assert stages.index("input_filled") < stages.index("inference_returned")
            assert stages.index("features_copied") < stages.index("features_unloaded")
    if model_storage == "rom":
        return report


@pytest.mark.parametrize("rom_buffer", (True, False))
def test_rom_uses_mapped_files_and_refuses_a_copying_file_object(reviewed, tmp_path, monkeypatch, rom_buffer):
    report = test_device_retains_integer_cache_unloads_features_and_composes_on_camera(
        reviewed, tmp_path, monkeypatch, False, False, "saved.bmp", "/flash", None,
        False, True, False, model_storage="rom", rom_buffer=rom_buffer)
    if rom_buffer:
        assert report["features_rom_mapped"] is True
        assert report["enlargement_rom_mapped"] is True
        assert report["model_storage"] == "rom"


def test_host_saves_received_result_only_on_pc(reviewed, tmp_path, monkeypatch):
    monkeypatch.setattr(
        host, "capture", lambda *a, **kw: {"status": "complete", "tiles_completed": 64}
    )

    class Camera:
        stopped = 0

        def version(self):
            return "5.0.1"

        def stop(self):
            self.stopped += 1

        def text(self):
            return ""

        def enable_fb(self):
            pass

        def get_jpeg(self, expected, timeout):
            assert expected == (1024, 1024)
            return b"test-transfer-bytes"

    output = tmp_path / "result"
    camera = Camera()
    host.run(camera, reviewed, output, check=False)
    assert (output / "result.jpg").read_bytes() == b"test-transfer-bytes"
    assert json.loads((output / "status.json").read_text())["status"] == "complete"
    assert camera.stopped == 2


def test_official_rgb_output_is_saved_as_png_without_jpeg_reencoding(
    reviewed, tmp_path, monkeypatch
):
    monkeypatch.setattr(host, "capture", lambda *a, **kw: {"status": "complete"})

    class Camera:
        def version(self):
            return "5.0.1"

        def stop(self):
            pass

        def text(self):
            return ""

        def enable_fb(self):
            pass

        def get_image(self, expected, timeout):
            assert expected == (1024, 1024)
            return Image.new("RGB", expected, (13, 27, 41))

    output = tmp_path / "result"
    host.run(Camera(), reviewed, output, check=False)
    with Image.open(output / "result.png") as image:
        assert image.getpixel((0, 0)) == (13, 27, 41)
    assert not (output / "result.jpg").exists()


def test_prediction_failure_is_not_hidden_by_stop_failure(
    reviewed, tmp_path, monkeypatch
):
    def fail(*args, **kwargs):
        raise ValueError("original prediction")

    monkeypatch.setattr(host, "capture", fail)

    class Camera:
        calls = 0

        def version(self):
            return "5.0.1"

        def stop(self):
            self.calls += 1
            if self.calls > 1:
                raise OSError("cleanup timeout")

        def text(self):
            return ""

        def enable_fb(self):
            pass

    with pytest.raises(RuntimeError) as failure:
        host.run(Camera(), reviewed, tmp_path / "result")
    assert "original prediction" in str(failure.value)
    assert "cleanup timeout" in str(failure.value)


def test_camera_error_stage_and_errno_reach_the_dialog(reviewed, tmp_path, monkeypatch):
    failure = {"status": "failed", "stage": "load_photo", "error_type": "OSError", "error_errno": 19}
    monkeypatch.setattr(host, "capture", lambda *args, **kwargs: failure)
    camera = types.SimpleNamespace(
        version=lambda: "5.0.1", stop=lambda: None, text=lambda: "", enable_fb=lambda: None
    )
    output = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="load_photo: OSError, errno 19"):
        host.run(camera, reviewed, output)
    assert json.loads((output / "report.json").read_text()) == failure
    assert (output / "metrics_only.zip").exists()


def test_load_check_and_full_job_use_identical_device_source(reviewed):
    full = host.settings_for(reviewed, False, "saved.bmp", (0, 0, 128))
    check = dict(full, load_only=True)
    assert host.script_for(full).replace("'load_only': False", "'load_only': True") == host.script_for(check)


def test_heap_summary_uses_rt1062_block_units_without_console_paths():
    text = "private photo name\nTINYSR_HEAP_BEGIN|loaded_features\nGC: free: 1829888\nmax free sz: 90309\nTINYSR_HEAP_END|loaded_features\nprivate photo name"
    sections = host.heap_sections(text)
    assert len(sections) == 1 and "private" not in sections[0]["text"]
    assert sections[0]["gc_block_bytes"] == 16
    assert sections[0]["max_free_bytes"] == 1444944


def test_load_only_host_never_requests_an_image(reviewed, tmp_path, monkeypatch):
    monkeypatch.setattr(host, "capture", lambda *args, **kwargs: {"status": "complete", "stage": "feature_load_only"})
    camera = types.SimpleNamespace(version=lambda: "5.0.1", stop=lambda: None,
                                   text=lambda: "", enable_fb=lambda: None)
    output = tmp_path / "load"
    host.run(camera, reviewed, output, check=False, photo="saved.bmp", load_only=True)
    assert not list(output.glob("result.*"))
    assert json.loads((output / "report.json").read_text())["stage"] == "feature_load_only"
