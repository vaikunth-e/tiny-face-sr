"""Exercise the real wire protocol and storage rules with simulated board hardware"""

from hashlib import sha256
import builtins
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from tinysr.camera.service import CameraClient, prepare_app
from tinysr.device.openmv.service import CameraService, serve, safe_name


def rt1062_boot():
    """Load the actual boot module with core stream APIs and no pyb dependency"""
    from importlib.resources import files

    class Input:
        def __init__(self):
            self.data = bytearray()

        def read(self, size):
            # an oversized blocking console read must never wait for unsent bytes
            assert size == 1 and self.data
            part = bytes(self.data[:size])
            del self.data[:size]
            return part

    class Output:
        def __init__(self):
            self.data = bytearray()
            self.connected = True

        def write(self, data):
            # force short writes and preserve all byte values without text conversion
            assert not isinstance(data, str)
            count = min(7, len(data))
            self.data.extend(data[:count])
            return count

    class Poll:
        def register(self, stream, mask):
            self.stream, self.mask = stream, mask

        def poll(self, timeout):
            ready = bool(self.stream.data) if self.mask == 1 else self.stream.connected
            return [(self.stream, self.mask)] if ready else []

    reader, writer = Input(), Output()
    keyboard, sensor_calls, started = [], [], []

    def stat(path):
        if path != "/TinyFaceSR/config.json":
            raise OSError("missing")
        return ()

    modules = {
        "sys": SimpleNamespace(
            stdin=SimpleNamespace(buffer=reader),
            stdout=SimpleNamespace(buffer=writer),
            path=[],
        ),
        "os": SimpleNamespace(stat=stat),
        "select": SimpleNamespace(poll=Poll, POLLIN=1, POLLOUT=4),
        "micropython": SimpleNamespace(kbd_intr=keyboard.append),
        "sensor": SimpleNamespace(
            RGB565="rgb565",
            QVGA="qvga",
            reset=lambda: sensor_calls.append("reset"),
            set_pixformat=lambda value: sensor_calls.append(value),
            set_framesize=lambda value: sensor_calls.append(value),
            skip_frames=lambda **kwargs: sensor_calls.append(kwargs),
        ),
        "image": SimpleNamespace(),
        "service": SimpleNamespace(
            CameraService=lambda root, hardware: (root, hardware),
            serve=lambda service, usb, clock: started.append((service, usb, clock)),
        ),
    }

    def load(name, *args, **kwargs):
        if name == "pyb":
            raise ImportError("no module named 'pyb'")
        return (
            modules[name]
            if name in modules
            else builtins.__import__(name, *args, **kwargs)
        )

    namespace = {"__builtins__": {**vars(builtins), "__import__": load}}
    source = files("tinysr.device.openmv").joinpath("service_boot.py").read_text()
    exec(compile(source, "service_boot.py", "exec"), namespace)
    return namespace, reader, writer, keyboard, sensor_calls, started


class Clock:
    def __init__(self):
        self.now = 0

    def ticks_ms(self):
        self.now += 1000
        return self.now

    @staticmethod
    def ticks_diff(now, then):
        return now - then


class Hardware:
    def capture(self, path):
        Image.new("RGB", (320, 240), "steelblue").save(path, format="BMP")

    def preview(self, _):
        from io import BytesIO

        stream = BytesIO()
        Image.new("RGB", (320, 240), "steelblue").save(stream, format="JPEG")
        return stream.getvalue()

    def upscale(self, photo, model, destination, roi):
        # simulate file creation only; this fixture is not an SR quality measurement
        Image.new("RGB", (1280, 960), "steelblue").save(destination, format="BMP")
        return {"tiles": 4}


@pytest.fixture
def service(tmp_path):
    root = tmp_path / "TinyFaceSR"
    for name in ("photos", "results", "models"):
        (root / name).mkdir(parents=True)
    (root / "models/c16-4x.tflite").write_bytes(b"fixture")
    (root / "config.json").write_text(json.dumps({"jpeg_quality": 90}))
    return CameraService(str(root), Hardware())


class Loopback:
    """Feed actual host bytes through the actual device dispatcher in fragments"""

    def __init__(self, service):
        self.service = service
        self.incoming = bytearray()
        self.outgoing = bytearray()
        self.commands = []
        self.closed = False

    def recv(self, _, timeout):
        result = bytes(self.incoming)
        self.incoming.clear()
        return result

    def send(self, data, timeout):
        count = min(len(data), 7)
        self.outgoing.extend(data[:count])
        return count

    def write(self, data):
        self.incoming.extend(data)
        self.commands.append(json.loads(data)["command"])
        serve(self.service, self, Clock(), iterations=1)
        return len(data)

    def read(self, size):
        result = bytes(self.outgoing[: min(size, 11)])
        del self.outgoing[: len(result)]
        return result

    def close(self):
        self.closed = True


def client_for(service):
    wire = Loopback(service)
    client = CameraClient("fixture", serial_factory=lambda *_, **__: wire)
    return client, wire


def test_resident_handshake_uses_plain_usb_mode(service):
    class ModeSwitchingUSB(Loopback):
        def __init__(self, _, *, baudrate, **options):
            super().__init__(service)
            self.debug_mode = baudrate in (921600, 12000000)

        def write(self, data):
            # reserved settings route bytes to firmware rather than to the Python app
            if self.debug_mode:
                raise AssertionError("Resident JSON reached the OpenMV debug protocol")
            return super().write(data)

    with CameraClient("fixture", serial_factory=ModeSwitchingUSB) as camera:
        assert camera.status["protocol"] == "tinysr.camera.v1"
        assert camera.preview().size == (320, 240)


@pytest.mark.parametrize("banner", [b"MPY: soft reboot\nWarning: startup\n", b"startup fragment "])
def test_resident_hello_ignores_startup_text_but_requires_checked_reply(service, banner):
    client, wire = client_for(service)
    wire.outgoing.extend(banner)
    with client:
        assert client.status["protocol"] == "tinysr.camera.v1"
        assert client.preview().size == (320, 240)


def test_startup_text_does_not_hide_a_stale_hello(service):
    client, wire = client_for(service)
    original = wire.write

    def replay(data):
        count = original(data)
        line, payload = bytes(wire.outgoing).split(b"\n", 1)
        header = json.loads(line[5:])
        header["id"] = "previous-session/1"
        wire.outgoing[:] = b"startup\nTSR1 " + json.dumps(header).encode() + b"\n" + payload
        return count

    wire.write = replay
    with pytest.raises(RuntimeError, match="invalid ID"), client:
        pass
    assert wire.closed


def test_resident_startup_text_is_bounded(service):
    client, wire = client_for(service)
    wire.outgoing.extend(b"startup\n" * 2100)
    with pytest.raises(RuntimeError, match="too large"), client:
        pass
    assert wire.closed


def test_startup_text_is_not_ignored_during_normal_commands(service):
    client, wire = client_for(service)
    with client:
        wire.outgoing.extend(b"unexpected console output\n")
        with pytest.raises(RuntimeError, match="did not answer"):
            client.preview()
    assert wire.closed


def test_file_lists_and_photo_open_with_micropython_string_rules(service, monkeypatch):
    from tinysr.device.openmv import service as device_service

    class CameraName(str):
        def lower(self):
            return CameraName(super().lower())

        def endswith(self, suffix):
            # reproduce the camera firmware's single-string suffix requirement
            if not isinstance(suffix, str):
                raise TypeError("can't convert tuple object to str implicitly")
            return super().endswith(suffix)

    from pathlib import Path

    photos = Path(service.root) / "photos"
    for name in ("photo.bmp", "photo.JPG", "photo.png", ".partial.bmp"):
        Image.new("RGB", (320, 240), "steelblue").save(photos / name)
    (photos / "notes.txt").write_text("not a photo")
    original_listdir = device_service.os.listdir
    monkeypatch.setattr(
        device_service.os,
        "listdir",
        lambda path: [CameraName(name) for name in original_listdir(path)],
    )
    client, _ = client_for(service)
    with client:
        assert client.files("photos") == ["photo.JPG", "photo.bmp", "photo.png"]
        assert client.files("results") == []
        assert client.files("models") == ["c16-4x.tflite"]
        _, payload = client.request("read", group="photos", name="photo.bmp")
        assert client.image(payload).size == (320, 240)


def test_rt1062_startup_imports_and_runs_without_pyb():
    namespace, _, _, keyboard, sensor_calls, started = rt1062_boot()
    namespace["start"]()
    assert keyboard == [3]
    assert sensor_calls == ["reset", "rgb565", "qvga", {"time": 1000}]
    assert len(started) == 1
    assert started[0][0][0] == "/TinyFaceSR"
    assert isinstance(started[0][1], namespace["USBStream"])


def test_resident_boot_allows_official_script_stop():
    official = pytest.importorskip("openmv")
    namespace, _, _, keyboard, _, _ = rt1062_boot()
    namespace["start"]()
    running = True

    def ioctl(channel, command):
        nonlocal running
        # OpenMV 5.0.1 ignores STDIN_STOP when mp_interrupt_char is -1
        assert keyboard[-1] != -1, "Resident app disables the firmware stop request"
        running = False

    sdk = object.__new__(official.Camera)
    sdk.get_channel = lambda **kwargs: 1
    sdk._channel_ioctl = ioctl
    sdk.read_status = lambda: {"stdin": running}
    sdk.stop(timeout=0.1)
    assert not running


def test_rt1062_console_reads_only_ready_bytes():
    namespace, reader, *_ = rt1062_boot()
    usb = namespace["USBStream"]()
    assert usb.recv(256, timeout=10) == b""
    reader.data.extend(bytes(range(256)))
    assert usb.recv(3) == b"\x00\x01\x02"
    assert usb.recv(256) == bytes(range(3, 256))
    assert usb.recv(256) == b""


def test_rt1062_binary_reply_preserves_jpeg_control_bytes_and_short_writes():
    from tinysr.device.openmv.service import reply

    namespace, _, writer, *_ = rt1062_boot()
    payload = bytes(range(256)) * 3
    reply(namespace["USBStream"](), "fixture/1", {}, payload)
    line, actual = bytes(writer.data).split(b"\n", 1)
    metadata = json.loads(line[5:])
    assert actual == payload
    assert metadata["bytes"] == len(payload)
    assert metadata["sha256"] == sha256(payload).hexdigest()


def test_rt1062_disconnected_writer_reports_no_progress():
    namespace, _, writer, *_ = rt1062_boot()
    writer.connected = False
    assert namespace["USBStream"]().send(b"data", timeout=1) == 0
    assert not writer.data


def test_resident_protocol_runs_through_rt1062_stream_adapter(service):
    namespace, reader, writer, *_ = rt1062_boot()
    usb = namespace["USBStream"]()

    class Wire(Loopback):
        def __init__(self):
            super().__init__(service)
            self.incoming, self.outgoing = reader.data, writer.data

        def write(self, data):
            reader.data.extend(data)
            serve(service, usb, Clock(), iterations=1)
            return len(data)

    wire = Wire()
    with CameraClient("fixture", serial_factory=lambda *_, **__: wire) as camera:
        assert camera.status["protocol"] == "tinysr.camera.v1"
        assert camera.preview().size == (320, 240)
        assert camera.files("models") == ["c16-4x.tflite"]


def test_camera_files_survive_client_disconnect_and_results_keep_original(service):
    client, wire = client_for(service)
    with client:
        assert client.preview().size == (320, 240)
        saved, _ = client.request("capture")
        original = service.path("photos", saved["name"])
        before = sha256(open(original, "rb").read()).hexdigest()
        assert client.files("photos") == [saved["name"]]
        result, _ = client.request(
            "upscale",
            photo=saved["name"],
            model="c16-4x.tflite",
            roi=[100, 60, 100, 100],
        )
        assert result["group"] == "results"
        _, payload = client.request("read", group="results", name=result["name"])
        assert client.image(payload).size == (1280, 960)
        assert sha256(open(original, "rb").read()).hexdigest() == before
        second, _ = client.request("capture")
        assert second["name"] != saved["name"]
    assert wire.closed
    assert "stop" not in wire.commands and "execute" not in wire.commands
    assert len(service.listing("photos")) == 2


@pytest.mark.parametrize(
    "name",
    ["../x", "/file.bmp", "C:\\file.bmp", ".partial.bmp", "a..bmp", "a\n.bmp", ""],
)
def test_camera_names_cannot_escape_the_library(name):
    with pytest.raises(ValueError):
        safe_name(name)


def test_device_error_is_readable_and_connection_remains_synchronized(service):
    client, _ = client_for(service)
    with client:
        with pytest.raises(RuntimeError, match="Draw a face rectangle"):
            photo = service.capture()
            client.request(
                "upscale", photo=photo["name"], model="c16-4x.tflite", roi=None
            )
        assert client.files("photos") == [photo["name"]]
        with pytest.raises(RuntimeError, match="not exposed"):
            client.request("read", group="models", name="c16-4x.tflite")


def test_checksum_failure_closes_connection(service):
    client, wire = client_for(service)
    with client:
        original = wire.write

        def corrupt(data):
            count = original(data)
            wire.outgoing[-1] ^= 1
            return count

        wire.write = corrupt
        with pytest.raises(RuntimeError, match="checksum"):
            client.preview()
        assert wire.closed


def test_old_session_reply_cannot_be_accepted_as_a_new_command(service):
    client, wire = client_for(service)
    with client:
        original = wire.write

        def replay(data):
            count = original(data)
            line, payload = bytes(wire.outgoing).split(b"\n", 1)
            header = json.loads(line[5:])
            header["id"] = "previous-session/2"
            wire.outgoing[:] = b"TSR1 " + json.dumps(header).encode() + b"\n" + payload
            return count

        wire.write = replay
        with pytest.raises(RuntimeError, match="invalid ID"):
            client.preview()
        assert wire.closed


def test_timeout_closes_connection_instead_of_reusing_unread_bytes(service):
    client, wire = client_for(service)
    with client:
        wire.read = lambda _: b""
        with pytest.raises(TimeoutError):
            client.request("capture", timeout=0.002)
        assert wire.closed


def test_failed_capture_is_not_listed_or_overwritten(service):
    def full_disk(path):
        with open(path, "wb") as stream:
            stream.write(b"incomplete")
        raise OSError("No space left")

    service.hardware.capture = full_disk
    with pytest.raises(OSError, match="No space"):
        service.capture()
    assert service.listing("photos") == []
    assert service.destination("photos", "photo", ".bmp")[0] == "photo_0002.bmp"


def test_autonomous_capture_and_upscale_need_no_viewer(service):
    wire = Loopback(service)
    service.interval = 1000
    service.config.update(
        auto_upscale=True, model="c16-4x.tflite", roi=[110, 60, 100, 100]
    )
    serve(service, wire, Clock(), iterations=2)
    assert len(service.listing("photos")) == len(service.listing("results")) == 2
    assert not wire.commands and not wire.outgoing


def test_request_fragments_and_oversize_input_do_not_execute_partial_json(service):
    wire = Loopback(service)
    # one read contains fragmented messages followed by a valid complete request
    wire.incoming.extend(b"x" * 1100 + b"\n" + b'{"id":1,"command":"capture"}\n')
    serve(service, wire, Clock(), iterations=1)
    assert service.listing("photos") == ["photo_0001.bmp"]


def test_prepared_app_reuses_c16_model_and_source_without_touching_camera(tmp_path):
    from importlib.resources import files
    from tinysr.models.registry import model_records, selected_artifact

    output = prepare_app(tmp_path / "install")
    app = output / "TinyFaceSR/app"
    for path in output.rglob("*.py"):
        compile(path.read_text(), str(path), "exec")
    c16 = next(row for row in model_records() if row["id"] == "C16")
    assert (
        output / "TinyFaceSR/models/c16-4x.tflite"
    ).read_bytes() == selected_artifact(c16, "residual_int8.tflite").read_bytes()
    assert (
        files("tinysr.device.openmv").joinpath("superresolution.py").read_text()
        in (app / "service_c16.py").read_text()
    )
    assert not any(output.rglob("*.pt"))
    with pytest.raises(FileExistsError):
        prepare_app(output)


def test_camera_worker_publishes_preview_and_closes_only_client(
    monkeypatch,
):
    from tinysr.camera import service_viewer

    calls = []
    ready = __import__("threading").Event()

    class Client:
        status = {"root": "/TinyFaceSR"}
        closed = False

        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            calls.append("close")

        def preview(self):
            ready.wait(2)
            worker.stop.set()
            calls.append("preview")
            return Image.new("RGB", (320, 240))

        def files(self, group):
            calls.append(group)
            return []

    monkeypatch.setattr(service_viewer, "CameraClient", Client)
    worker = service_viewer.CameraWorker("fixture")
    ready.set()
    worker.thread.join(3)
    assert not worker.thread.is_alive()
    assert calls == ["preview", "close"]
    assert worker.latest[1].size == (320, 240)
    assert worker.results.get_nowait()[0] == "connected"
