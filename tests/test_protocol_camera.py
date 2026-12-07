"""Check official-client delegation and result decoding without physical USB"""


import pytest
from tinysr.camera.protocol_camera import ProtocolCamera


class SDK:
    def __init__(self, port, **kwargs):
        assert port == "fixture"
        self.calls = []
        self.frames = iter([])

    def connect(self):
        self.calls.append("connect")

    def disconnect(self):
        self.calls.append("disconnect")

    def stop(self, timeout=None):
        self.calls.append(("stop", timeout))

    def exec(self, script, timeout=None):
        self.calls.append(("exec", script, timeout))

    def version(self):
        return {"firmware_version": (5, 0, 1)}

    def read_stdout(self):
        return None

    def streaming(self, enabled):
        self.calls.append(("streaming", enabled))

    def read_frame(self):
        return next(self.frames, None)


def test_official_api_used_for_version_script_stdout_and_stream():
    with ProtocolCamera("fixture", sdk_factory=SDK) as camera:
        assert camera.version() == "5.0.1"
        camera.execute("print('ready')")
        camera.enable_fb()
        assert camera.text() == ""
        sdk = camera.sdk
    assert sdk.calls == [
        "connect",
        ("exec", "print('ready')", 30),
        ("streaming", True),
        ("stop", 30),
        "disconnect",
    ]


def test_restart_close_does_not_stop_the_restarted_app():
    camera = ProtocolCamera("fixture", sdk_factory=SDK)
    camera.execute("installed main")
    camera.port.close()
    assert camera.sdk.calls[-1] == "disconnect"
    assert not any(isinstance(c, tuple) and c[0] == "stop" for c in camera.sdk.calls)


def test_primary_exception_survives_cleanup_failure():
    class Broken(SDK):
        def stop(self, timeout=None):
            raise RuntimeError("stop failed")

    camera = ProtocolCamera("fixture", sdk_factory=Broken)
    with pytest.raises(ValueError, match="original"), camera:
        raise ValueError("original")
    assert camera.sdk.calls[-1] == "disconnect"


def test_rgb_receive_skips_stale_preview_and_preserves_pixels():
    camera = ProtocolCamera("fixture", sdk_factory=SDK)
    camera.sdk.frames = iter(
        [
            {"width": 1, "height": 1, "data": b"abc"},
            {"width": 2, "height": 1, "data": b"abcdef"},
        ]
    )
    image = camera.get_image(expected=(2, 1), timeout=1)
    assert image.tobytes() == b"abcdef"
    camera.close()


def test_malformed_rgb_is_rejected():
    camera = ProtocolCamera("fixture", sdk_factory=SDK)
    camera.sdk.frames = iter([{"width": 2, "height": 1, "data": b"bad"}])
    with pytest.raises(ValueError, match="byte count"):
        camera.get_image(expected=(2, 1), timeout=1)
    camera.close()


def test_adapter_calls_match_the_installed_official_sdk():
    official = pytest.importorskip("openmv")
    # execute the real SDK wrappers with only their wire operations replaced
    sdk = object.__new__(official.Camera)
    sdk.get_channel = lambda **kw: 1
    sdk.read_status = lambda: {"stdin": False}
    sdk._channel_ioctl = lambda *a: None
    sdk._channel_write = lambda *a: None
    sdk.stop(timeout=30)
    sdk.exec("print('ready')", timeout=30)
    sdk.streaming(True)
    for name in ("connect", "disconnect", "read_stdout", "read_frame", "version"):
        assert callable(getattr(official.Camera, name))
