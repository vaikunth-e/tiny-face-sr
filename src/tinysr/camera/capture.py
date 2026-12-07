"""Shared QVGA acquisition for live previews, stills and evaluation inputs"""

import time
from contextlib import ExitStack
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from PIL import Image

from .protocol_camera import ProtocolCamera
from .usbdbg import OpenMV

QVGA = (320, 240)
READY = "TINYSR_CAPTURE_READY"
PREVIEW = """import sensor
sensor.reset()
sensor.set_pixformat(sensor.RGB565)
sensor.set_framesize(sensor.QVGA)
sensor.skip_frames(time=1000)
print('TINYSR_CAPTURE_READY')
while True:
    sensor.snapshot()
"""


@dataclass(frozen=True)
class Frame:
    """One received QVGA frame, retaining either legacy JPEG bytes or decoded RGB"""

    jpeg: bytes | None
    number: int
    received_at: float
    rgb: bytes | None = None

    def image(self) -> Image.Image:
        """Decode a detached RGB image on demand"""
        if self.rgb is not None:
            return Image.frombytes("RGB", QVGA, self.rgb)
        with Image.open(BytesIO(self.jpeg)) as image:
            return image.convert("RGB")

    def save(self, path: str | Path) -> Path:
        """Save a new JPEG while keeping live RGB pixels unchanged in memory"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = path.open("xb")
        try:
            with stream:
                if self.jpeg is not None:
                    stream.write(self.jpeg)
                else:
                    self.image().save(stream, "JPEG", quality=100, subsampling=0)
        except OSError:
            path.unlink(missing_ok=True)
            raise
        return path


class CameraStream:
    """Context-managed USB session; open, read and close on the same thread"""

    def __init__(self, port: str, *, legacy=False):
        self.port = port
        self.legacy = legacy
        self._session = None

    def __enter__(self):
        if self._session is not None:
            raise RuntimeError("Camera session is already open")
        with ExitStack() as startup:
            camera = startup.enter_context((OpenMV if self.legacy else ProtocolCamera)(self.port))
            if self.legacy:
                camera.start(PREVIEW)
                camera.wait_token(READY, timeout=8)
            else:
                # use the negotiated channel protocol supported by firmware 5.0.1
                camera.stop()
                for _ in range(64):
                    if not camera.text():
                        break
                camera.enable_fb()
                camera.execute(PREVIEW)
                deadline = time.monotonic() + 8
                console = ""
                while READY not in console:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Camera preview did not report ready")
                    console = (console + camera.text())[-8192:]
                    if READY not in console:
                        time.sleep(0.01)
            self._number = 0
            self._camera = camera
            self._session = startup.pop_all()
        return self

    def __exit__(self, *error):
        session, self._session = self._session, None
        return session.__exit__(*error)

    def read(self, timeout: float = 2.0) -> Frame:
        """Receive the next available JPEG or raise on a stalled or broken session"""
        if self._session is None:
            raise RuntimeError("Open the camera session before reading")
        if timeout <= 0:
            raise ValueError("Frame timeout must be positive")
        if not self.legacy:
            image = self._camera.get_image(expected=QVGA, timeout=timeout)
            self._number += 1
            # avoid another JPEG encoding before preview, face detection or desktop SR
            return Frame(None, self._number, time.monotonic(), image.tobytes())
        deadline = time.monotonic() + timeout
        while (remaining := deadline - time.monotonic()) > 0:
            jpeg = self._camera.get_jpeg(expected=QVGA, timeout=remaining)
            if jpeg is not None:
                self._number += 1
                return Frame(jpeg, self._number, time.monotonic())
            # only pause when the firmware has no frame queued
            time.sleep(min(0.003, remaining))
        raise TimeoutError("No QVGA JPEG received")


def capture(port, output):
    """Save one full camera frame through the live capture API"""
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a new capture destination")
    with CameraStream(port) as camera:
        return camera.read(timeout=10).save(output)
