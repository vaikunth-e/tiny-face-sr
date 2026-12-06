"""Boot the resident service from the camera's TinyFaceSR directory"""

import os
import sys
import time
import sensor
import image
from pyb import USB_VCP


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

    usb = USB_VCP()
    usb.setinterrupt(-1)
    serve(CameraService(root, Hardware()), usb, time)
