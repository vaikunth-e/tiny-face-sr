"""Client for a resident camera app; never stop or inject a sensor script"""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from secrets import token_hex
from time import monotonic

from PIL import Image

PROTOCOL = "tinysr.camera.v1"
MAX_IMAGE_BYTES = 12_000_000


class CameraClient:
    """Serialize commands over one USB serial connection owned by the caller"""

    def __init__(self, port, *, serial_factory=None, timeout=120):
        if serial_factory is None:
            from serial import Serial

            serial_factory = Serial
        # 921600 selects OpenMV's debug protocol instead of the resident USB stream
        self.port = serial_factory(port, baudrate=115200, timeout=0.1, write_timeout=3)
        self.timeout, self.sequence = timeout, 0
        self.session = token_hex(8)
        self.closed = False
        reset = getattr(self.port, "reset_input_buffer", None)
        if reset is not None:
            try:
                reset()
            except Exception:
                self.close()
                raise

    def __enter__(self):
        try:
            status, _ = self.request("hello", timeout=5)
            if status.get("protocol") != PROTOCOL:
                raise RuntimeError("The camera runs an incompatible TinyFaceSR service")
            self.status = status
        except Exception:
            self.close()
            raise
        return self

    def __exit__(self, *_):
        # closing the viewer leaves the resident camera application running
        self.close()

    def close(self):
        if not self.closed:
            self.closed = True
            self.port.close()

    def _read(self, size, deadline):
        data = bytearray()
        while len(data) < size:
            if monotonic() >= deadline:
                raise TimeoutError("Camera reply timed out; reconnect before retrying")
            part = self.port.read(size - len(data))
            if part:
                data.extend(part)
        return bytes(data)

    def request(self, command, *, timeout=None, **arguments):
        """Return checked metadata and bytes, closing on a broken or corrupt transfer"""
        if self.closed:
            raise RuntimeError("Camera connection is closed")
        self.sequence += 1
        transaction = self.session + "/" + str(self.sequence)
        raw = (
            json.dumps({"id": transaction, "command": command, **arguments}).encode()
            + b"\n"
        )
        if len(raw) > 1025:
            raise ValueError("Camera request exceeds 1024 bytes")
        deadline = monotonic() + (self.timeout if timeout is None else timeout)
        try:
            offset = 0
            while offset < len(raw):
                count = self.port.write(raw[offset:])
                if not count:
                    raise OSError("Camera command write stopped")
                offset += count
            line = bytearray()
            skipped = 0
            while True:
                while not line.endswith(b"\n"):
                    line.extend(self._read(1, deadline))
                    if skipped + len(line) > 16384:
                        raise RuntimeError("Camera reply header is too large")
                if line.startswith(b"TSR1 "):
                    break
                if command != "hello":
                    raise RuntimeError(
                        "TinyFaceSR app did not answer; install it and cold-reset the camera"
                    )
                # startup console text may arrive after USB reconnect; require our own reply
                prefix = line.find(b"TSR1 ")
                if prefix >= 0:
                    line = line[prefix:]
                    break
                skipped += len(line)
                line = bytearray()
            header = json.loads(line[5:])
            size = header["bytes"]
            if (
                header["id"] != transaction
                or type(size) is not int
                or not 0 <= size <= MAX_IMAGE_BYTES
            ):
                raise RuntimeError("Camera reply has an invalid ID or byte count")
            payload = self._read(size, deadline)
            if sha256(payload).hexdigest() != header["sha256"]:
                raise RuntimeError("Camera image checksum failed")
        except Exception:
            # unread bytes cannot be mistaken for a new successful command
            self.close()
            raise
        if not header["ok"]:
            raise RuntimeError(header.get("error", "Camera command failed"))
        return header["data"], payload

    def preview(self):
        """Receive a viewing JPEG without saving a new camera photo"""
        _, payload = self.request("preview", timeout=5)
        return self.image(payload)

    @staticmethod
    def image(payload):
        """Decode a received viewing copy without changing the camera original"""
        with Image.open(BytesIO(payload)) as image:
            image.load()
            return image.convert("RGB")

    def files(self, group):
        """List camera filenames without scanning its USB mass-storage drive"""
        metadata, payload = self.request("list", group=group)
        names = json.loads(payload)
        if (
            not isinstance(names, list)
            or len(names) != metadata["count"]
            or any(not isinstance(name, str) for name in names)
        ):
            raise RuntimeError("Camera file list is invalid")
        return names


def prepare_app(output):
    """Write an installable boot-drive tree without touching an attached camera"""
    from importlib.resources import files
    import shutil

    from tinysr.models.registry import model_records, selected_artifact

    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a new camera-app output directory")
    target = output / "TinyFaceSR"
    for name in ("app", "models", "photos", "results"):
        (target / name).mkdir(parents=True, exist_ok=True)
    source = files("tinysr.device.openmv")
    for name in ("service.py", "service_boot.py"):
        (target / "app" / name).write_text(
            source.joinpath(name).read_text(), encoding="utf-8"
        )
    # reuse maintained C16 inference and geometry definitions instead of copying an experiment
    c16 = next(row for row in model_records() if row["id"] == "C16")
    digest = c16["artifacts"]["residual_int8.tflite"]["sha256"]
    runtime = "import gc, image, time, ml, uhashlib, ubinascii\n"
    runtime += f"MODEL_BYTES=11152\nMODEL_SHA256={digest!r}\n"
    runtime += "def millis():\n    return time.ticks_ms()\ndef difference(start):\n    return time.ticks_diff(millis(), start)\n"
    runtime += files("tinysr.common").joinpath("geometry.py").read_text() + "\n"
    runtime += source.joinpath("superresolution.py").read_text()
    (target / "app/service_c16.py").write_text(runtime, encoding="utf-8")
    shutil.copyfile(
        selected_artifact(c16, "residual_int8.tflite"), target / "models/c16-4x.tflite"
    )
    (target / "config.json").write_text(
        json.dumps(
            {
                "jpeg_quality": 90,
                "capture_interval_ms": 0,
                "auto_upscale": False,
                "model": "c16-4x.tflite",
                "roi": [110, 60, 100, 100],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    boot = """# load the installed app without involving the desktop viewer
import os
import sys

for parent in ("/sdcard", "/sd", "/flash", ""):
    app = parent + "/TinyFaceSR/app"
    try:
        os.stat(app + "/service_boot.py")
    except OSError:
        continue
    sys.path.insert(0, app)
    from service_boot import start
    start()
    break
else:
    raise OSError("TinyFaceSR/app is missing from the camera")
"""
    (output / "main.py").write_text(boot, encoding="utf-8")
    return output
