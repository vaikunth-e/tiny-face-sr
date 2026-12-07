"""Check viewer routing, serial ownership and recovery without a physical camera"""

from threading import Event
from types import SimpleNamespace

import pytest
from PIL import Image
from tinysr.camera import service_viewer
from tinysr.camera import tiled_viewer as bridge


def test_square_selection_preserves_size_and_stays_inside_photo():
    assert bridge.square_roi((300, 200, 20, 35), (320, 240)) == (285, 200, 35)
    with pytest.raises(ValueError):
        bridge.square_roi((0, 0, 300, 100), (320, 240))


def fake_device(calls):
    class Device:
        def __init__(self, port):
            calls.append("open-debug")
            self.port = SimpleNamespace(close=lambda: calls.append("close-port"))
            self.parts = iter(["TINYSR_SPLIT_STAGE|ti", "le 1/64\n"])

        def __enter__(self):
            return self

        def __exit__(self, *args):
            calls.append("exit-debug")

        def stop(self):
            calls.append("stop")

        def text(self):
            return next(self.parts, "")

        def execute(self, script):
            assert "/main.py" in script
            calls.append("boot")

    return Device


@pytest.mark.parametrize("failure", [False, True])
def test_camera_job_returns_local_image_and_restarts_resident_on_every_outcome(
    tmp_path, monkeypatch, failure
):
    from tinysr.evaluation import tiled_demo

    monkeypatch.setattr(tiled_demo, "settings_for", lambda *a: {})
    monkeypatch.setattr(bridge, "RESULTS", tmp_path / "results")
    calls, progress = [], []

    def execute(camera, review, output, **arguments):
        assert arguments == {"check": False, "photo": "saved.bmp", "roi": (20, 30, 100)}
        camera.text()
        camera.text()
        if failure:
            raise ValueError("simulated prediction failure")
        output.mkdir(parents=True)
        Image.new("RGB", (1024, 1024)).save(output / "result.jpg")

    arguments = ("port", "saved.bmp", (20, 30, 100), Event(), progress.append)
    if failure:
        with pytest.raises(RuntimeError, match="Diagnostics"):
            bridge.run_job(*arguments, factory=fake_device(calls), execute=execute)
    else:
        name, image = bridge.run_job(
            *arguments, factory=fake_device(calls), execute=execute
        )
        assert name == "run_0001/result.jpg" and image.size == (1024, 1024)
        assert bridge.computer_results() == [name]
        assert bridge.read_result(name)[1].size == (1024, 1024)
    assert calls[-2:] == ["boot", "close-port"]
    assert calls.count("exit-debug") == 1
    assert progress[0] == "tile 1/64"


def test_cancel_checks_on_worker_thread_and_still_restarts_camera(
    tmp_path, monkeypatch
):
    from tinysr.evaluation import tiled_demo

    monkeypatch.setattr(tiled_demo, "settings_for", lambda *a: {})
    monkeypatch.setattr(bridge, "RESULTS", tmp_path)
    stop = Event()
    stop.set()
    calls = []

    def execute(camera, *args, **kwargs):
        camera.text()

    with pytest.raises(RuntimeError, match="cancelled"):
        bridge.run_job(
            "port",
            "saved.bmp",
            (0, 0, 128),
            stop,
            lambda text: None,
            factory=fake_device(calls),
            execute=execute,
        )
    assert calls[-2:] == ["boot", "close-port"]


def test_progress_does_not_reenable_controls_mid_job():
    ui = service_viewer.CameraViewer.__new__(service_viewer.CameraViewer)
    ui.busy = True
    values = []
    ui.status = SimpleNamespace(set=values.append)
    ui.handle("progress", "tile 8/64", None)
    assert ui.busy and values == ["tile 8/64"]


def test_existing_upscale_button_routes_gan_to_camera_with_selected_photo():
    ui = service_viewer.CameraViewer.__new__(service_viewer.CameraViewer)
    ui.original = ("photos/saved.bmp", Image.new("RGB", (320, 240)))
    ui.image = ui.original[1]
    ui.mode = "photo"
    ui.selection = (100, 50, 80, 100)
    ui.model = SimpleNamespace(get=lambda: bridge.GAN_MODEL)
    ui.worker = SimpleNamespace(live=Event())
    ui.worker.live.set()
    ui.draw = lambda image: None
    commands = []
    ui.command = lambda *a, **kw: commands.append((a, kw))
    ui.upscale()
    assert commands == [
        (("upscale_gan",), {"photo": "saved.bmp", "roi": (90, 50, 100)})
    ]
    assert ui.selection == (90, 50, 100, 100) and not ui.worker.live.is_set()


def test_computer_browser_refuses_arbitrary_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(bridge, "RESULTS", tmp_path)
    with pytest.raises(ValueError):
        bridge.read_result("../other.jpg")


def test_worker_releases_serial_for_gan_and_reopens_resident_afterward(monkeypatch):
    from queue import Queue, SimpleQueue

    worker = service_viewer.CameraWorker.__new__(service_viewer.CameraWorker)
    worker.stop, worker.live = Event(), Event()
    worker.live.set()
    worker.commands = Queue()
    worker.results = SimpleQueue()
    worker.commands.put(("upscale_gan", {"photo": "saved.bmp", "roi": (1, 2, 100)}))
    clients = []

    class Client:
        def __init__(self, *args, **kwargs):
            self.status = {}
            self.closed = False
            clients.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

        def close(self):
            self.closed = True

        def preview(self):
            worker.stop.set()
            return Image.new("RGB", (320, 240))

    def execute(port, photo, roi, stop, progress):
        assert clients[0].closed and len(clients) == 1
        progress("tile 64/64")
        return "run_0001/result.jpg", Image.new("RGB", (1024, 1024))

    monkeypatch.setattr(service_viewer, "CameraClient", Client)
    monkeypatch.setattr(service_viewer, "run_job", execute)
    worker.run("port")
    assert len(clients) == 2 and all(c.closed for c in clients)
    results = []
    while not worker.results.empty():
        results.append(worker.results.get())
    assert [r[0] for r in results] == ["connected", "progress", "upscale_gan"]
    assert results[-1][1][1].size == (1024, 1024)


def test_prediction_and_restart_failures_are_both_reported(tmp_path, monkeypatch):
    from tinysr.evaluation import tiled_demo

    monkeypatch.setattr(tiled_demo, "settings_for", lambda *a: {})
    monkeypatch.setattr(bridge, "RESULTS", tmp_path)
    calls = []
    Device = fake_device(calls)
    count = 0

    def factory(port):
        nonlocal count
        count += 1
        if count == 2:
            raise OSError("restart unavailable")
        return Device(port)

    def execute(*a, **kw):
        raise ValueError("original prediction failure")

    with pytest.raises(RuntimeError) as failure:
        bridge.run_job(
            "fixture",
            "source.bmp",
            (0, 0, 128),
            Event(),
            lambda _: None,
            factory=factory,
            execute=execute,
        )
    assert "original prediction failure" in str(failure.value)
    assert "restart unavailable" in str(failure.value)
