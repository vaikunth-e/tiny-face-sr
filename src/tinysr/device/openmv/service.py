"""Resident camera commands; sensor access and file writes stay on the board"""

import os

try:
    import ujson as json
except ImportError:
    import json

PROTOCOL = "tinysr.camera.v1"
PREFIX = b"TSR1 "
MAX_REQUEST = 1024


def safe_name(name):
    # accept filenames only, never an absolute path or a parent directory
    if not isinstance(name, str) or not name or len(name) > 96:
        raise ValueError("Invalid filename")
    if any(
        c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_."
        for c in name
    ):
        raise ValueError("Use a filename from the camera list")
    if name.startswith(".") or ".." in name:
        raise ValueError("Use a filename from the camera list")
    return name


class CameraService:
    """Own the camera files independently of any connected viewer"""

    def __init__(self, root, hardware):
        self.root, self.hardware = root, hardware
        with open(root + "/config.json") as stream:
            self.config = json.load(stream)
        self.quality = int(self.config.get("jpeg_quality", 90))
        if not 40 <= self.quality <= 95:
            raise ValueError("jpeg_quality must be between 40 and 95")
        self.interval = int(self.config.get("capture_interval_ms", 0))
        if self.interval and self.interval < 1000:
            raise ValueError("capture_interval_ms must be zero or at least 1000")
        self.last_error = None

    def path(self, group, name):
        # all externally supplied names remain inside the three public directories
        if group not in ("photos", "results", "models"):
            raise ValueError("Unknown camera folder")
        return self.root + "/" + group + "/" + safe_name(name)

    def listing(self, group):
        # ignore unfinished writes and expose only image or deployment model files
        suffixes = (".tflite",) if group == "models" else (".bmp", ".jpg", ".png")
        self.path(group, "check")
        return sorted(
            name
            for name in os.listdir(self.root + "/" + group)
            # MicroPython accepts a single suffix, not CPython's tuple shortcut
            if not name.startswith(".")
            and any(name.lower().endswith(suffix) for suffix in suffixes)
        )

    def destination(self, group, stem, suffix):
        # completed files and unfinished files both reserve their sequence number
        number = 1
        while True:
            name = "%s_%04d%s" % (stem, number, suffix)
            final = self.path(group, name)
            partial = self.root + "/" + group + "/." + name
            try:
                os.stat(final)
            except OSError:
                try:
                    os.stat(partial)
                except OSError:
                    return name, final, partial
            number += 1

    def capture(self):
        # save RGB565 as BMP so the SR input avoids another JPEG encode/decode
        name, final, partial = self.destination("photos", "photo", ".bmp")
        self.hardware.capture(partial)
        os.rename(partial, final)
        return {"name": name, "group": "photos", "width": 320, "height": 240}

    def upscale(self, photo, model, roi):
        # this deployment accepts only the known C16 contract, not desktop weights
        if photo not in self.listing("photos") or model not in self.listing("models"):
            raise ValueError("Choose an existing photo and camera model")
        if not isinstance(roi, (list, tuple)) or len(roi) != 4:
            raise ValueError("Draw a face rectangle before running C16")
        if any(type(value) is not int for value in roi):
            raise ValueError("Rectangle coordinates must be whole pixels")
        x, y, width, height = roi
        if (
            min(x, y) < 0
            or min(width, height) <= 0
            or x + width > 320
            or y + height > 240
        ):
            raise ValueError("Rectangle must fit the 320x240 photo")
        name, final, partial = self.destination("results", "c16", ".bmp")
        details = self.hardware.upscale(
            self.path("photos", photo), self.path("models", model), partial, roi
        )
        os.rename(partial, final)
        return {
            "name": name,
            "group": "results",
            "width": 1280,
            "height": 960,
            "details": details,
        }

    def dispatch(self, request):
        # return metadata and either bytes or a file path for the transport layer
        command = request.get("command")
        if command == "hello":
            return {
                "protocol": PROTOCOL,
                "root": self.root,
                "width": 320,
                "height": 240,
                "sr_model": "C16 4x only",
                "last_error": self.last_error,
                "capture_interval_ms": self.interval,
            }, None
        if command == "list":
            group = request.get("group")
            names = self.listing(group)
            # keep a growing library out of the bounded reply header
            return {"count": len(names)}, json.dumps(names).encode()
        if command == "preview":
            return {"width": 320, "height": 240}, self.hardware.preview(self.quality)
        if command == "capture":
            return self.capture(), None
        if command == "read":
            group, name = request.get("group"), request.get("name")
            if group == "models":
                raise ValueError("Model downloads are not exposed by this camera API")
            if name not in self.listing(group):
                raise ValueError("File is not in the camera list")
            return {}, self.path(group, name)
        if command == "upscale":
            return (
                self.upscale(
                    request.get("photo"), request.get("model"), request.get("roi")
                ),
                None,
            )
        raise ValueError("Unknown camera command")


def reply(usb, sequence, metadata, payload=None, *, error=None):
    # hash and stream files in small chunks instead of loading a full photo twice
    import hashlib
    import binascii

    size = os.stat(payload)[6] if isinstance(payload, str) else len(payload or b"")
    digest = hashlib.sha256()
    if isinstance(payload, str):
        with open(payload, "rb") as stream:
            while True:
                chunk = stream.read(4096)
                if not chunk:
                    break
                digest.update(chunk)
    else:
        digest.update(payload or b"")
    header = {
        "id": sequence,
        "ok": error is None,
        "data": metadata,
        "bytes": size,
        "sha256": binascii.hexlify(digest.digest()).decode(),
    }
    if error is not None:
        header["error"] = str(error)

    def send(data):
        # a USB write may accept only part of the requested buffer
        view = memoryview(data)
        offset = 0
        while offset < len(view):
            count = usb.send(view[offset:], timeout=2000)
            if not count:
                raise OSError("Viewer disconnected during transfer")
            offset += count

    send(PREFIX + json.dumps(header).encode() + b"\n")
    if isinstance(payload, str):
        with open(payload, "rb") as stream:
            while True:
                chunk = stream.read(4096)
                if not chunk:
                    break
                send(chunk)
    elif payload:
        send(payload)


def serve(service, usb, clock, *, iterations=None):
    # keep capture active after disconnect and bound malformed request storage
    pending = bytearray()
    dropping = False
    last_capture = clock.ticks_ms()
    count = 0
    while iterations is None or count < iterations:
        count += 1
        chunk = usb.recv(256, timeout=10)
        for value in chunk or b"":
            if value != 10:
                if not dropping:
                    pending.append(value)
                    if len(pending) > MAX_REQUEST:
                        pending = bytearray()
                        dropping = True
                continue
            line, pending = bytes(pending), bytearray()
            if dropping:
                dropping = False
                continue
            sequence = None
            try:
                request = json.loads(line)
                sequence = request["id"]
                metadata, payload = service.dispatch(request)
            except Exception as error:
                metadata, payload = {}, None
                failure = str(error)
            else:
                failure = None
            try:
                reply(usb, sequence, metadata, payload, error=failure)
            except OSError:
                # file writes have completed even if the viewer cannot receive the reply
                pending = bytearray()
        if (
            service.interval
            and clock.ticks_diff(clock.ticks_ms(), last_capture) >= service.interval
        ):
            last_capture = clock.ticks_ms()
            try:
                photo = service.capture()
                if service.config.get("auto_upscale", False):
                    service.upscale(
                        photo["name"],
                        service.config.get("model", "c16-4x.tflite"),
                        service.config.get("roi"),
                    )
                service.last_error = None
            except Exception as error:
                service.last_error = str(error)
