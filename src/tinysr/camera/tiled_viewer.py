"""Connect the existing viewer to camera-owned tiled execution"""

from pathlib import Path

from PIL import Image

GAN_MODEL = "Small GAN 8× (camera)"
RESULTS = Path("work/camera_gan_results")


def square_roi(rectangle, size):
    """Enclose the selected rectangle in a square and shift it inside the image"""
    x, y, width, height = rectangle
    side = max(width, height)
    if min(width, height) <= 0 or side > min(size):
        raise ValueError(
            "Select a smaller face rectangle that fits a square inside the photo"
        )
    left = min(max(round(x + (width - side) / 2), 0), size[0] - side)
    top = min(max(round(y + (height - side) / 2), 0), size[1] - side)
    return left, top, side


def computer_results():
    """List only generated GAN images beneath the computer-results directory"""
    return sorted(
        p.relative_to(RESULTS).as_posix()
        for p in RESULTS.glob("run_*/result.*")
        if p.suffix in (".jpg", ".png")
    )


def read_result(name):
    """Open a listed computer result without reading from the camera"""
    path = RESULTS / name
    if name not in computer_results():
        raise ValueError("Choose a saved computer result")
    with Image.open(path) as image:
        return "computer/" + name, image.convert("RGB")


def restart_resident(port, factory):
    """Start the unchanged installed boot file and leave it running when USB closes"""
    camera = factory(port)
    try:
        camera.stop()
        for _ in range(64):
            if not camera.text():
                break
        camera.execute("""
for path in ("/main.py", "/flash/main.py"):
    try:
        with open(path) as stream:
            source = stream.read()
    except OSError:
        continue
    exec(compile(source, path, "exec"), globals())
    break
else:
    raise OSError("Installed camera boot file is missing")
""")
    finally:
        # the normal USBDBG context exit would stop the resident app just started
        camera.port.close()


def run_job(port, photo, roi, stop, progress, *, factory=None, execute=None):
    """Perform SR on the camera, save the received JPEG locally and restore the app"""
    from tinysr.evaluation.tiled_demo import run, settings_for

    from .protocol_camera import ProtocolCamera

    factory, execute = factory or ProtocolCamera, execute or run
    # validate the local split before interrupting the resident application
    settings_for("work/split_int8_02", False, photo, roi)
    number = 1
    while (output := RESULTS / f"run_{number:04d}").exists():
        number += 1

    class Observed:
        def __init__(self, camera):
            self.camera, self.pending = camera, ""

        def __getattr__(self, name):
            return getattr(self.camera, name)

        def text(self):
            if stop.is_set():
                raise InterruptedError("Upscaling cancelled")
            part = self.camera.text()
            self.pending += part
            while "\n" in self.pending:
                line, self.pending = self.pending.split("\n", 1)
                if line.startswith("TINYSR_SPLIT_STAGE|"):
                    progress(line.split("|", 1)[1])
            return part

    primary_error = recovery_error = None
    try:
        with factory(port) as camera:
            execute(
                Observed(camera),
                "work/split_int8_02",
                output,
                check=False,
                photo=photo,
                roi=roi,
            )
    except Exception as error:
        primary_error = error
    finally:
        progress("Restarting camera application…")
        try:
            restart_resident(port, factory)
        except Exception as error:
            recovery_error = error
    if primary_error is not None:
        message = f"GAN execution failed: {primary_error}. Diagnostics: {output}"
        if recovery_error is not None:
            message += f". Camera restart also failed: {recovery_error}"
        raise RuntimeError(message) from primary_error
    if recovery_error is not None:
        raise RuntimeError(
            f"Image saved in {output}, but camera restart failed: {recovery_error}"
        ) from recovery_error
    path = output / "result.png"
    if not path.exists():
        path = output / "result.jpg"
    with Image.open(path) as image:
        result = image.convert("RGB")
    return path.relative_to(RESULTS).as_posix(), result
