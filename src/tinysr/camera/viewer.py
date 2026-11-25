"""Desktop application for live OpenMV preview and post-capture review"""

from collections import deque
import json
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
from time import monotonic

from PIL import Image

from .capture import CameraStream, QVGA
from .photos import upscale_photo


def discover_ports():
    """List serial ports without opening them and identify OpenMV candidates"""
    try:
        from serial.tools.list_ports import comports
    except ImportError as error:
        raise RuntimeError(
            'Install the camera extra with python -m pip install -e ".[camera]"'
        ) from error

    ports = sorted(comports(), key=lambda port: port.device)
    # include the current RT1062 ID and the legacy ID used by older firmware
    openmv = {
        port.device
        for port in ports
        if (port.vid, port.pid) in {(0x37C5, 0x1060), (0x1209, 0xABD1)}
        or "openmv"
        in " ".join(
            value
            for value in (port.manufacturer, port.product, port.description)
            if value
        ).lower()
    }
    return tuple(port.device for port in ports), openmv


class Preview:
    """Give the GUI the latest frame while one worker owns the USB port"""

    def __init__(self, port):
        self.stop = Event()
        self.latest = None
        self.error = None
        self.phase = f"Opening {port} and starting the camera"
        self.thread = Thread(target=self._receive, args=(port,), daemon=True)
        self.thread.start()

    def _receive(self, port):
        try:
            with CameraStream(port) as camera:
                self.phase = f"Waiting for a QVGA JPEG on {port}"
                while not self.stop.is_set():
                    frame = camera.read()
                    # publish one complete frame; never queue stale previews
                    self.latest = (frame, frame.image())
                    if frame.number == 1:
                        self.phase = f"Receiving frames on {port}"
        except Exception as error:
            if not self.stop.is_set():
                self.error = f"{self.phase}\n{error}"


class FrameRate:
    """Measure host presentation cadence rather than sensor or timer ticks"""

    def __init__(self):
        self.samples = deque()

    def record(self, now):
        self.samples.append(now)
        while len(self.samples) > 2 and now - self.samples[1] >= 2:
            self.samples.popleft()
        if len(self.samples) > 1 and now > self.samples[0]:
            return (len(self.samples) - 1) / (now - self.samples[0])
        return 0.0


class PreviewBenchmark:
    """Count displayed frames and delivery gaps across a continuous preview"""

    def __init__(self):
        self.first_time = self.last_time = None
        self.first_frame = self.displayed = 0
        self.max_gap = 0.0

    def record(self, now, number):
        if self.first_time is None:
            self.first_time = now
            self.first_frame = number
        else:
            self.max_gap = max(self.max_gap, now - self.last_time)
        self.last_time = now
        self.displayed += 1
        elapsed = now - self.first_time
        if elapsed < 60:
            return None
        received = number - self.first_frame
        fps = (self.displayed - 1) / elapsed
        return {
            "schema": "tinysr.preview_benchmark.v1",
            "preview_dimensions": list(QVGA),
            "elapsed_seconds": round(elapsed, 4),
            "displayed_frames": self.displayed,
            "received_frames": received + 1,
            "displayed_fps": round(fps, 4),
            "received_fps": round(received / elapsed, 4),
            "max_display_gap_ms": round(self.max_gap * 1000, 4),
            "above_20_displayed_fps": fps > 20,
        }


def launch(
    port=None, *, photos=Path("work/camera_photos"), device="auto", benchmark=None
):
    """Run the viewer on the Tk main thread; load PyTorch only for C16"""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from PIL import ImageTk

    photos = Path(photos)
    if benchmark is not None and benchmark.exists():
        raise FileExistsError("Choose a new benchmark report path")
    root = tk.Tk()
    root.title("TinySR Camera")
    root.minsize(720, 565)
    root.columnconfigure(0, weight=1)
    root.rowconfigure(1, weight=1)
    bar = ttk.Frame(root, padding=8)
    bar.grid(row=0, column=0, sticky="ew")
    port_value = tk.StringVar(value=port or "")
    status = tk.StringVar(value="Connect an OpenMV camera or open a photo")
    ttk.Label(bar, text="Port").pack(side="left")
    port_picker = ttk.Combobox(bar, textvariable=port_value, width=10)
    port_picker.pack(side="left", padx=6)
    canvas = tk.Canvas(
        root, background="#161d28", highlightthickness=0, cursor="crosshair"
    )
    canvas.grid(row=1, column=0, sticky="nsew", padx=8)
    footer = ttk.Frame(root, padding=8)
    footer.grid(row=2, column=0, sticky="ew")
    ttk.Label(root, textvariable=status, padding=(8, 0, 8, 8)).grid(row=3, sticky="w")

    preview = None
    shown_frame = None
    rate = FrameRate()
    performance = PreviewBenchmark()
    source = enhanced = None
    selection = anchor = None
    mode = "live"
    layout = None
    rendered = None
    result = SimpleQueue()
    busy = False
    closing = False
    latest_photo = None
    last_phase = None

    def draw(image):
        nonlocal rendered, layout
        width, height = max(1, canvas.winfo_width()), max(1, canvas.winfo_height())
        scale = min(width / image.width, height / image.height, 2.0)
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        left, top = (width - size[0]) // 2, (height - size[1]) // 2
        layout = (left, top, *size)
        rendered = ImageTk.PhotoImage(image.resize(size, Image.Resampling.BILINEAR))
        canvas.delete("all")
        canvas.create_image(left, top, anchor="nw", image=rendered)
        if mode == "photo" and selection:
            x, y, w, h = selection
            canvas.create_rectangle(
                left + x * size[0] / image.width,
                top + y * size[1] / image.height,
                left + (x + w) * size[0] / image.width,
                top + (y + h) * size[1] / image.height,
                outline="#60eac4",
                width=2,
            )

    def show(next_mode):
        nonlocal mode, shown_frame, rate, performance, anchor
        mode = next_mode
        anchor = None
        image = {"photo": source, "result": enhanced}.get(mode)
        if image is not None:
            draw(image)
        elif mode == "live":
            shown_frame = None
            rate = FrameRate()
            performance = PreviewBenchmark()
            canvas.delete("all")
            status.set(
                "Waiting for live frames" if preview else "Connect an OpenMV camera"
            )
        elif mode == "photo":
            canvas.delete("all")

    def refresh_ports():
        try:
            ports, candidates = discover_ports()
        except (OSError, RuntimeError) as error:
            messagebox.showerror("Serial port scan failed", str(error), parent=root)
            return
        port_picker.configure(values=ports)
        if port_value.get().strip() in ports:
            status.set("Choose a port and click Connect")
        elif len(candidates) == 1:
            selected = next(iter(candidates))
            port_value.set(selected)
            status.set(f"Detected OpenMV on {selected}")
        elif ports:
            status.set("Select the camera port from the list")
        else:
            status.set("No serial ports found. Connect the camera and click Refresh.")

    def connect():
        nonlocal preview, last_phase
        if preview:
            preview.stop.set()
            status.set("Disconnecting camera")
            return
        if closing:
            return
        if not port_value.get().strip():
            refresh_ports()
        selected = port_value.get().strip()
        if not selected:
            return
        preview = Preview(selected)
        last_phase = None
        connect_button.configure(text="Disconnect")
        show("live")
        status.set(preview.phase)

    def choose_photo(path):
        nonlocal source, enhanced, selection, anchor
        with Image.open(path) as image:
            source = image.convert("RGB")
        enhanced = selection = anchor = None
        show("photo")
        status.set(f"{Path(path).name} · {source.width}×{source.height}")

    def take():
        nonlocal latest_photo
        # save precisely the frame owned by the current live canvas
        if (
            mode != "live"
            or shown_frame is None
            or not preview
            or not preview.thread.is_alive()
            or preview.stop.is_set()
        ):
            status.set("Show a connected live preview before taking a photo")
            return
        try:
            number = 1
            while (path := photos / f"photo_{number:04}.jpg").exists():
                number += 1
            latest_photo = shown_frame.save(path)
            status.set(f"Saved {path.name}")
        except OSError as error:
            messagebox.showerror("Capture failed", str(error), parent=root)

    def open_photo():
        if busy:
            return
        initial = photos if photos.is_dir() else photos.parent
        path = filedialog.askopenfilename(
            parent=root,
            initialdir=initial,
            initialfile=latest_photo.name if latest_photo else "",
            filetypes=[("Photos", "*.jpg *.jpeg *.png")],
        )
        if path:
            try:
                choose_photo(path)
            except (OSError, ValueError) as error:
                messagebox.showerror("Open failed", str(error), parent=root)

    def point(event):
        left, top, width, height = layout
        x = round((event.x - left) * source.width / width)
        y = round((event.y - top) * source.height / height)
        return max(0, min(source.width, x)), max(0, min(source.height, y))

    def start_selection(event):
        nonlocal anchor
        if mode == "photo" and source is not None and layout and not busy:
            anchor = point(event)

    def resize_selection(event):
        nonlocal selection
        if anchor is not None and mode == "photo" and not busy:
            x, y = point(event)
            left, top = min(anchor[0], x), min(anchor[1], y)
            w, h = abs(x - anchor[0]), abs(y - anchor[1])
            selection = (left, top, w, h) if w and h else None
            draw(source)

    def finish_selection(event):
        nonlocal anchor
        resize_selection(event)
        anchor = None

    def upscale(neural):
        nonlocal busy
        if busy or source is None:
            return
        if neural and selection is None:
            show("photo")
            status.set("Drag a box around the face in the original photo")
            return
        image, roi = source, selection if neural else None
        busy = True
        status.set("Upscaling selected photo")

        def work():
            try:
                result.put((upscale_photo(image, roi, device=device), None))
            except Exception as error:
                result.put((None, str(error)))

        Thread(target=work, daemon=True).start()

    def save_result():
        if enhanced is None or busy:
            return
        path = filedialog.asksaveasfilename(
            parent=root,
            defaultextension=".png",
            filetypes=[("PNG", "*.png")],
        )
        if path:
            try:
                with Path(path).open("xb") as stream:
                    enhanced.save(stream, format="PNG")
                status.set(f"Saved {Path(path).name}")
            except OSError as error:
                messagebox.showerror("Save failed", str(error), parent=root)

    def poll():
        nonlocal preview, shown_frame, busy, enhanced, benchmark, last_phase
        if preview and not preview.thread.is_alive():
            connection_error = preview.error
            status.set(
                "Camera connection failed"
                if connection_error
                else "Camera disconnected"
            )
            preview = shown_frame = None
            connect_button.configure(text="Connect")
            if mode == "live":
                canvas.delete("all")
            if connection_error and not closing:
                messagebox.showerror(
                    "Camera connection failed",
                    connection_error
                    + "\n\nClose OpenMV IDE, verify the port, and click Connect to retry.",
                    parent=root,
                )
        if closing and preview is None:
            root.destroy()
            return
        if preview and mode == "live" and not preview.stop.is_set():
            if preview.phase != last_phase:
                status.set(preview.phase)
                last_phase = preview.phase
            item = preview.latest
            if item is not None and item[0] is not shown_frame:
                shown_frame, image = item
                draw(image)
                now = monotonic()
                fps = rate.record(now)
                fps_text.set(f"QVGA · {fps:.1f} displayed FPS")
                if benchmark is not None:
                    report = performance.record(now, shown_frame.number)
                    if report is not None:
                        try:
                            benchmark.parent.mkdir(parents=True, exist_ok=True)
                            with benchmark.open("x", encoding="utf-8") as stream:
                                json.dump(report, stream, indent=2)
                            status.set(
                                f"Benchmark saved · {report['displayed_fps']:.2f} FPS"
                            )
                        except OSError as error:
                            status.set(f"Benchmark save failed: {error}")
                        benchmark = None
        else:
            fps_text.set("")
        try:
            image, error = result.get_nowait()
        except Empty:
            pass
        else:
            busy = False
            if error:
                messagebox.showerror("Upscale failed", error, parent=root)
                status.set("Upscale failed")
            else:
                enhanced = image
                show("result")
                status.set(f"Upscaled photo · {image.width}×{image.height}")
        root.after(10, poll)

    def close():
        nonlocal closing
        closing = True
        if preview:
            preview.stop.set()

    def redraw(_):
        image = {"photo": source, "result": enhanced}.get(mode)
        if image is not None:
            draw(image)

    connect_button = ttk.Button(bar, text="Connect", command=connect)
    connect_button.pack(side="left")
    ttk.Button(bar, text="Refresh", command=refresh_ports).pack(
        side="left", padx=(6, 0)
    )
    port_picker.bind("<Return>", lambda _: connect())
    for label, action in (
        ("Live", lambda: show("live")),
        ("Take photo", take),
        ("Open photo", open_photo),
    ):
        ttk.Button(bar, text=label, command=action).pack(side="left", padx=(6, 0))
    fps_text = tk.StringVar()
    ttk.Label(bar, textvariable=fps_text).pack(side="right")
    for label, action in (
        ("Original", lambda: show("photo") if source else open_photo()),
        ("Bicubic 4×", lambda: upscale(False)),
        ("Face C16 4×", lambda: upscale(True)),
        ("Result", lambda: show("result") if enhanced else None),
        ("Save result", save_result),
    ):
        ttk.Button(footer, text=label, command=action).pack(side="left", padx=(0, 6))
    canvas.bind("<ButtonPress-1>", start_selection)
    canvas.bind("<B1-Motion>", resize_selection)
    canvas.bind("<ButtonRelease-1>", finish_selection)
    canvas.bind("<Configure>", redraw)
    root.protocol("WM_DELETE_WINDOW", close)
    root.after(10, poll)
    if port:
        root.after_idle(connect)
    root.mainloop()
