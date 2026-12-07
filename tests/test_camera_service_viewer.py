"""Exercise the real Tk controls with the real camera protocol and simulated images"""

import os
from time import monotonic, sleep
from types import SimpleNamespace

import pytest
from PIL import Image

from test_camera_service import service, client_for
from tinysr.camera import service_viewer, viewer

# opt in for GUI checks so ordinary tests do not require a display server
pytestmark = pytest.mark.skipif(
    os.environ.get("TINYSR_GUI_TESTS") != "1",
    reason="set TINYSR_GUI_TESTS=1 with a display",
)


def wait_for(ui, predicate):
    deadline = monotonic() + 4
    while monotonic() < deadline:
        ui.root.update()
        if predicate():
            assert not ui.callback_errors
            return
        sleep(0.005)
    raise AssertionError(f"Viewer did not reach expected state: {ui.status.get()}")


@pytest.fixture
def window(service, monkeypatch):
    import tkinter as tk
    from tkinter import messagebox
    from pathlib import Path

    Image.new("RGB", (320, 240), "steelblue").save(
        Path(service.root) / "photos/existing.bmp"
    )
    monkeypatch.setattr(viewer, "discover_ports", lambda: (("fixture",), {"fixture"}))
    monkeypatch.setattr(
        service_viewer, "CameraClient", lambda *_, **__: client_for(service)[0]
    )
    errors, callbacks = [], []
    monkeypatch.setattr(
        messagebox, "showerror", lambda *args, **kwargs: errors.append(args)
    )
    root = tk.Tk()
    root.geometry("900x650")
    root.report_callback_exception = lambda *error: callbacks.append(error)
    ui = service_viewer.CameraViewer(root)
    ui.callback_errors, ui.command_errors = callbacks, errors
    try:
        wait_for(ui, lambda: ui.connected and not ui.busy)
        yield ui
    finally:
        if ui.worker:
            ui.worker.stop.set()
            ui.worker.thread.join(2)
        root.destroy()


def test_photo_browser_refresh_and_open_show_existing_camera_bmp(window):
    ui = window
    assert ui.connect_button.cget("text") == "Disconnect"
    assert "disabled" in ui.upscale_button.state()
    ui.open_button.invoke()
    wait_for(ui, lambda: not ui.busy)
    tree = ui.trees["photos"]
    assert tree.get_children() == ("existing.bmp",)
    ui.browser_refresh.invoke()
    wait_for(ui, lambda: not ui.busy)
    tree.selection_set("existing.bmp")
    ui.root.update()
    ui.browser_open.invoke()
    wait_for(ui, lambda: not ui.busy and ui.mode == "photo")
    assert ui.browser is None
    assert ui.original[0] == "photos/existing.bmp"
    assert ui.image.size == (320, 240)
    assert not ui.command_errors


def test_capture_upscale_and_original_result_controls(window):
    ui = window
    ui.take_button.invoke()
    wait_for(ui, lambda: not ui.busy and ui.original is not None)
    original = ui.original
    assert ui.mode == "photo"
    assert "photo_0001.bmp" in ui.files["photos"]
    ui.select_button.invoke()
    left, top, width, height = ui.layout
    ui.begin(SimpleNamespace(x=left + width // 4, y=top + height // 4))
    ui.finish(SimpleNamespace(x=left + width // 2, y=top + height // 2))
    assert "disabled" not in ui.upscale_button.state()
    ui.upscale_button.invoke()
    wait_for(ui, lambda: not ui.busy and ui.result is not None)
    assert ui.image.size == (1280, 960)
    assert ui.mode == "result"
    ui.original_button.invoke()
    assert ui.image is original[1]
    ui.result_button.invoke()
    assert ui.image is ui.result[1]
    assert not ui.command_errors


def test_disconnect_and_reconnect_release_and_reopen_client(window):
    ui = window
    ui.connect_button.invoke()
    wait_for(ui, lambda: ui.worker is None)
    assert ui.connect_button.cget("text") == "Connect"
    assert "disabled" in ui.take_button.state()
    ui.connect_button.invoke()
    wait_for(ui, lambda: ui.connected and not ui.busy)
    assert ui.files["photos"] == ["existing.bmp"]
    assert not ui.command_errors


def test_gan_model_uses_same_button_and_reopens_computer_result(
    window, tmp_path, monkeypatch
):
    from tinysr.camera import tiled_viewer

    ui = window
    monkeypatch.setattr(tiled_viewer, "RESULTS", tmp_path / "gan-results")
    calls = []

    def camera_job(port, photo, roi, stop, progress):
        calls.append((photo, roi))
        progress("tile 64/64")
        target = tiled_viewer.RESULTS / "run_0001/result.jpg"
        target.parent.mkdir(parents=True)
        Image.new("RGB", (1024, 1024), "steelblue").save(target)
        return "run_0001/result.jpg", Image.new("RGB", (1024, 1024), "steelblue")

    monkeypatch.setattr(service_viewer, "run_job", camera_job)
    ui.open_photo("photos", "existing.bmp")
    wait_for(ui, lambda: not ui.busy and ui.mode == "photo")
    original = ui.original
    ui.model.set(tiled_viewer.GAN_MODEL)
    ui.selection = (100, 50, 80, 100)
    ui.update_controls()
    ui.upscale_button.invoke()
    wait_for(ui, lambda: not ui.busy and ui.result is not None)
    assert calls == [("existing.bmp", (90, 50, 100))]
    assert ui.result[0] == "computer/run_0001/result.jpg"
    assert ui.image.size == (1024, 1024) and ui.original is original
    ui.original_button.invoke()
    assert ui.image is original[1]
    ui.result_button.invoke()
    assert ui.image is ui.result[1]
    ui.open_button.invoke()
    wait_for(ui, lambda: not ui.busy)
    ui.tabs.select(2)
    tree = ui.trees["computer"]
    tree.selection_set("run_0001/result.jpg")
    ui.root.update()
    ui.browser_open.invoke()
    wait_for(ui, lambda: not ui.busy and ui.browser is None)
    assert ui.image.size == (1024, 1024) and not ui.command_errors
