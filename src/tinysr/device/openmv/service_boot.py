"""Boot the resident service from the camera's TinyFaceSR directory"""

import os
import sys
import time
import sensor
import image
import select
import micropython


class USBStream:
    """Adapt binary console streams to the resident command loop on the RT1062"""

    def __init__(self):
        # binary streams preserve JPEG bytes instead of translating line endings
        self.reader = sys.stdin.buffer
        self.writer = sys.stdout.buffer
        self.read_ready = select.poll()
        self.read_ready.register(self.reader, select.POLLIN)
        self.write_ready = select.poll()
        self.write_ready.register(self.writer, select.POLLOUT)

    def recv(self, size, *, timeout=10):
        # a stream read waits for its requested count, so consume only ready bytes
        events = self.read_ready.poll(timeout)
        data = bytearray()
        while len(data) < size and any(event[1] & select.POLLIN for event in events):
            part = self.reader.read(1)
            if not part:
                break
            data.extend(part)
            events = self.read_ready.poll(0)
        return bytes(data)

    def send(self, data, *, timeout=2000):
        # the protocol handles short writes and treats no progress as a disconnect
        events = self.write_ready.poll(timeout)
        if not any(event[1] & select.POLLOUT for event in events):
            return 0
        return self.writer.write(memoryview(data)[:256]) or 0


class Hardware:
    """Adapt resident commands to OpenMV sensor and image operations"""

    def __init__(self):
        # initialize the sensor once at boot rather than on every viewer connection
        sensor.reset()
        sensor.set_pixformat(sensor.RGB565)
        sensor.set_framesize(sensor.QVGA)
        sensor.skip_frames(time=1000)

    def preview(self, quality):
        # this JPEG is a viewing copy, not the saved RGB565 training input
        frame = sensor.snapshot()
        return bytes(frame.to_jpeg(copy=True, quality=quality))

    def capture(self, path):
        sensor.snapshot().save(path)

    def upscale(self, photo, model_path, destination, roi):
        # import the small deployment runtime only when a saved photo needs SR
        import gc
        import service_c16 as sr

        if sr.model_sha256(model_path) != sr.MODEL_SHA256:
            raise ValueError(
                "Only the bundled, verified C16 4x deployment model is supported"
            )
        tiles = sr.plan(roi, max_tiles=16)
        if not tiles:
            raise ValueError(
                "Use a smaller face rectangle: C16 permits at most 16 tiles"
            )
        frame = full = model = None
        try:
            frame = image.Image(photo, copy_to_fb=True)
            if (frame.width(), frame.height()) != (320, 240):
                raise ValueError("C16 requires a 320x240 saved photo")
            full = image.Image(1280, 960, image.RGB565)
            full.draw_image(frame, 0, 0, x_scale=4, y_scale=4, hint=image.BICUBIC)
            model = sr.validated_model(model_path)
            start = time.ticks_ms()
            for tile in tiles:
                sr.apply_tile(frame, full, model, tile, roi)
            elapsed = time.ticks_diff(time.ticks_ms(), start)
            full.save(destination)
            return {"tiles": len(tiles), "neural_ms": elapsed, "scale": 4}
        finally:
            frame = full = model = None
            gc.collect()


def start():
    # support the current SD mount, older SD mount and boot-directory layouts
    root = None
    for parent in ("/sdcard", "/sd", "/flash", ""):
        candidate = parent + "/TinyFaceSR"
        try:
            os.stat(candidate + "/config.json")
        except OSError:
            continue
        root = candidate
        break
    if root is None:
        raise OSError("Install TinyFaceSR/config.json on the camera boot drive")
    sys.path.insert(0, root + "/app")
    from service import CameraService, serve

    # the RT1062 has no pyb module; use its existing MicroPython USB console
    # commands arrive as JSON; keep interrupts enabled for the SDK's script stop
    micropython.kbd_intr(3)
    usb = USBStream()
    serve(CameraService(root, Hardware()), usb, time)
