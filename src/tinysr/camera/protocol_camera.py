"""Adapt the official OpenMV channel protocol to the tiled execution interface"""

from time import monotonic, sleep
from types import SimpleNamespace

from PIL import Image


class ProtocolCamera:
    """Use the negotiated protocol instead of legacy fixed-size USBDBG commands"""

    def __init__(self, port, *, sdk_factory=None):
        if sdk_factory is None:
            from openmv import Camera

            sdk_factory = Camera
        self.sdk = sdk_factory(port, timeout=2, max_retry=2)
        self.closed = False
        try:
            self.sdk.connect()
        except BaseException:
            self.sdk.disconnect()
            raise
        # retain the close-only interface used to leave the restarted app running
        self.port = SimpleNamespace(close=self.close)

    def __enter__(self):
        return self

    def __exit__(self, error_type, *_):
        try:
            self.stop()
        except Exception:
            if error_type is None:
                raise
        finally:
            self.close()

    def close(self):
        if not self.closed:
            self.closed = True
            self.sdk.disconnect()

    def version(self):
        return ".".join(map(str, self.sdk.version()["firmware_version"]))

    def stop(self):
        self.sdk.stop(timeout=30)

    def execute(self, script):
        self.sdk.exec(script, timeout=30)

    def text(self):
        return self.sdk.read_stdout() or ""

    def enable_fb(self):
        self.sdk.streaming(True)

    def get_image(self, expected=None, *, timeout=60):
        """Receive the SDK's decoded RGB image without a second JPEG encoding"""
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            frame = self.sdk.read_frame()
            if frame is None:
                sleep(0.05)
                continue
            size = (frame["width"], frame["height"])
            if expected is not None and size != expected:
                # discard an earlier sensor preview while waiting for the final image
                continue
            if len(frame["data"]) != size[0] * size[1] * 3:
                raise ValueError("Camera frame has an invalid RGB byte count")
            return Image.frombytes("RGB", size, bytes(frame["data"]))
        raise TimeoutError("The camera did not deliver the completed image")
