"""Exercise shared camera acquisition, saved photos and preview accounting"""

import struct
import sys
from io import BytesIO
from types import ModuleType, SimpleNamespace

import pytest
from PIL import Image, ImageChops
from tinysr.camera import capture, viewer
from tinysr.camera.photos import upscale_photo
from tinysr.camera.usbdbg import CMD, OpenMV
from tinysr.camera.viewer import PreviewBenchmark


def test_benchmark_repeated_saves_preserve_previous_reports(tmp_path):
    import json

    path = tmp_path / "reports/fps.json"
    saved = [viewer.save_benchmark(path, {"session": n}) for n in range(3)]
    assert [item.name for item in saved] == ["fps.json", "fps_001.json", "fps_002.json"]
    assert [json.loads(item.read_text()) for item in saved] == [
        {"session": n} for n in range(3)
    ]


def test_benchmark_concurrent_saves_do_not_replace_each_other(tmp_path):
    import json
    from concurrent.futures import ThreadPoolExecutor

    # two open viewers may complete their measurements at the same time
    path = tmp_path / "fps.json"
    with ThreadPoolExecutor(max_workers=4) as pool:
        saved = list(
            pool.map(lambda n: viewer.save_benchmark(path, {"session": n}), range(8))
        )
    assert len(set(saved)) == 8
    assert sorted(json.loads(item.read_text())["session"] for item in saved) == list(
        range(8)
    )


def jpeg(size=(320, 240)):
    buffer = BytesIO()
    Image.new("RGB", size, "steelblue").save(buffer, format="JPEG")
    return buffer.getvalue()


def test_list_serial_ports_identifies_new_and_legacy_openmv(monkeypatch):
    def port(device, vid=None, pid=None, description=None):
        return SimpleNamespace(
            device=device,
            vid=vid,
            pid=pid,
            description=description,
            product=None,
            manufacturer=None,
        )

    list_ports = ModuleType("serial.tools.list_ports")
    ports = [
        port("COM2", description="Bluetooth"),
        port("COM5", 0x1209, 0xABD1),
        port("COM6", 0x37C5, 0x1060),
        port("COM7", description="OpenMV Cam"),
    ]
    list_ports.comports = lambda: ports
    monkeypatch.setitem(sys.modules, "serial.tools.list_ports", list_ports)
    assert viewer.discover_ports() == (
        ("COM2", "COM5", "COM6", "COM7"),
        {"COM5", "COM6", "COM7"},
    )


def test_preview_worker_reports_first_frame_failure(monkeypatch):
    class Camera:
        def __init__(self, port):
            assert port == "COM6"

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def read(self):
            raise TimeoutError("No QVGA JPEG received")

    monkeypatch.setattr(viewer, "CameraStream", Camera)
    preview = viewer.Preview("COM6")
    preview.thread.join(1)
    assert not preview.thread.is_alive()
    assert preview.error == "Waiting for a QVGA JPEG on COM6\nNo QVGA JPEG received"


def test_stream_and_still_share_exact_jpeg(monkeypatch, tmp_path):
    frames = [None, jpeg(), jpeg()]
    closed = []

    class Camera:
        def __init__(self, port):
            assert port == "fake"

        def __enter__(self):
            return self

        def __exit__(self, *_):
            closed.append(True)

        def start(self, script):
            assert "sensor.QVGA" in script
            assert "sleep_ms" not in script

        def wait_token(self, token, timeout):
            assert token == capture.READY

        def get_jpeg(self, expected, *, timeout):
            assert expected == (320, 240) and timeout > 0
            return frames.pop(0)

    monkeypatch.setattr(capture, "OpenMV", Camera)
    output = tmp_path / "photos/saved.jpg"
    with capture.CameraStream("fake", legacy=True) as live:
        frame = live.read()
        assert frame.number == 1
        assert frame.image().size == (320, 240)
        assert frame.save(output) == output
        with pytest.raises(FileExistsError):
            frame.save(output)
    assert closed == [True] and output.read_bytes() == frame.jpeg


def test_failed_camera_start_closes_session(monkeypatch):
    closed = []

    class Camera:
        def __init__(self, port):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            closed.append(True)

        def start(self, script):
            raise OSError("camera unplugged")

    monkeypatch.setattr(capture, "OpenMV", Camera)
    with pytest.raises(OSError, match="unplugged"), capture.CameraStream("fake", legacy=True):
        pytest.fail("camera failed to open")
    assert closed == [True]


def test_desktop_stream_uses_official_client_and_keeps_rgb_pixels(monkeypatch, tmp_path):
    from test_protocol_camera import SDK
    from tinysr.camera.protocol_camera import ProtocolCamera

    sessions = []
    pixels = bytes((12, 34, 56)) * (320 * 240)

    class PreviewSDK(SDK):
        def __init__(self, port, **kwargs):
            super().__init__(port, **kwargs)
            sessions.append(self)
            self.console = iter((None, "TINYSR_CAP", "TURE_READY\n"))
            self.frames = iter((None, {"width": 320, "height": 240, "data": pixels}))

        def read_stdout(self):
            return next(self.console, None)

    monkeypatch.setattr(capture, "ProtocolCamera", lambda port: ProtocolCamera(port, sdk_factory=PreviewSDK))

    def legacy_forbidden(*_):
        pytest.fail("desktop default must not send legacy USBDBG commands")

    monkeypatch.setattr(capture, "OpenMV", legacy_forbidden)
    with capture.CameraStream("fixture") as live:
        frame = live.read()
        assert frame.number == 1 and frame.jpeg is None
        assert frame.image().tobytes() == pixels
        # returned images are detached from the retained frame
        frame.image().putpixel((0, 0), (0, 0, 0))
        assert frame.image().tobytes() == pixels
    assert sessions[0].calls == ["connect", ("stop", 30), ("streaming", True),
                                  ("exec", capture.PREVIEW, 30), ("stop", 30), "disconnect"]
    path = capture.capture("fixture", tmp_path / "still.jpg")
    with Image.open(path) as saved:
        assert saved.size == capture.QVGA and saved.format == "JPEG"
    assert len(sessions) == 2 and sessions[1].calls[-1] == "disconnect"


def test_desktop_protocol_start_failure_closes_the_port(monkeypatch):
    from test_protocol_camera import SDK
    from tinysr.camera.protocol_camera import ProtocolCamera

    sessions = []

    class Broken(SDK):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            sessions.append(self)

        def exec(self, *_args, **_kwargs):
            raise OSError("preview startup failed")

    monkeypatch.setattr(capture, "ProtocolCamera", lambda port: ProtocolCamera(port, sdk_factory=Broken))
    with pytest.raises(OSError, match="preview startup failed"), capture.CameraStream("fixture"):
        pytest.fail("startup failure must not enter the preview loop")
    assert sessions[0].calls[-1] == "disconnect"


def test_framebuffer_rejects_wrong_image_dimensions(monkeypatch):
    image = jpeg((160, 120))
    reply = iter([struct.pack("<III", 320, 240, len(image)), image])
    calls = []
    camera = object.__new__(OpenMV)
    monkeypatch.setattr(camera, "cmd", lambda *args: calls.append(args))
    monkeypatch.setattr(camera, "read", lambda *args, **kwargs: next(reply))
    with pytest.raises(RuntimeError, match="framebuffer header"):
        camera.get_jpeg(expected=(320, 240), timeout=0.5)
    assert calls == [(CMD["frame_size"], 12), (CMD["frame_dump"], len(image))]


def test_benchmark_counts_displayed_not_received_frames():
    benchmark = PreviewBenchmark()
    for index in range(1200):
        assert benchmark.record(index / 20, index * 2 + 1) is None
    report = benchmark.record(60, 2401)
    assert report["displayed_fps"] == 20.0
    assert report["received_fps"] == 40.0
    assert report["max_display_gap_ms"] == 50.0
    assert not report["above_20_displayed_fps"]


def test_photo_upscale_uses_real_c16_and_retains_exterior():
    pytest.importorskip("torch")
    source = Image.new("RGB", (320, 240), (118, 140, 88))
    source.paste((235, 31, 142), (120, 55, 130, 70))
    roi = (110, 50, 32, 32)
    baseline = upscale_photo(source)
    enhanced = upscale_photo(source, roi, device="cpu")
    assert enhanced.size == baseline.size == (1280, 960)
    difference = ImageChops.difference(enhanced, baseline).getbbox()
    assert difference is not None
    assert 440 <= difference[0] < difference[2] <= 568
    assert 200 <= difference[1] < difference[3] <= 328
    with pytest.raises(ValueError, match="320×240"):
        upscale_photo(baseline)
