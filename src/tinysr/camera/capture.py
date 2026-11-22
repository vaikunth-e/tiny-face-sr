"""Shared QVGA acquisition for live previews, stills and evaluation inputs"""

from contextlib import ExitStack
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import time

from PIL import Image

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
    """One received QVGA frame with a session-local number and host arrival time"""

    jpeg: bytes
    number: int
    received_at: float

    def image(self) -> Image.Image:
        """Decode a detached RGB image on demand"""
        with Image.open(BytesIO(self.jpeg)) as image:
            return image.convert("RGB")

    def save(self, path: str | Path) -> Path:
        """Save the original camera preview bytes to a new JPEG file"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = path.open("xb")
        try:
            with stream:
                stream.write(self.jpeg)
        except OSError:
            path.unlink(missing_ok=True)
            raise
        return path


class CameraStream:
    """Context-managed USB session; open, read and close on the same thread"""

    def __init__(self, port: str):
        self.port = port
        self._session = None

    def __enter__(self):
        if self._session is not None:
            raise RuntimeError("Camera session is already open")
        with ExitStack() as startup:
            camera = startup.enter_context(OpenMV(self.port))
            camera.start(PREVIEW)
            camera.wait_token(READY, timeout=8)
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
