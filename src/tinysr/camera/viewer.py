"""Desktop application for live OpenMV preview and post-capture review"""

from collections import deque
import json
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
from time import monotonic

from PIL import Image, ImageOps

from .capture import CameraStream, QVGA
from .photos import upscale_photo, upscale_aligned_photo
from .faces import DEFAULT_MODEL, detect_faces
from .alignment import crop_from_face, crop_from_rectangle
from tinysr.models.registry import library_models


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
        """Own the USB connection in one thread and publish the latest complete frame"""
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
        """Count real frame arrivals or presentations rather than GUI timer callbacks"""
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
        """Count real frame arrivals or presentations rather than GUI timer callbacks"""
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


def save_benchmark(path, report):
    """Save a report under the requested name or the next unused numbered name"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    number = 0
    while True:
        candidate = (
            path
            if number == 0
            else path.with_name(f"{path.stem}_{number:03d}{path.suffix}")
        )
        try:
            # exclusive creation preserves earlier reports, including concurrent saves
            stream = candidate.open("x", encoding="utf-8")
        except FileExistsError:
            number += 1
            continue
        with stream:
            json.dump(report, stream, indent=2)
        return candidate


def launch(
    port=None,
    *,
    photos=Path("work/camera_photos"),
    device="auto",
    benchmark=None,
    face_model=DEFAULT_MODEL,
):
    """Run the viewer on the Tk main thread; load PyTorch only for C16"""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from PIL import ImageTk

    photos = Path(photos)
    root = tk.Tk()
    root.title("TinySR Camera")
    root.minsize(820, 600)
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
    face_bar = ttk.Frame(root, padding=8)
    face_bar.grid(row=3, column=0, sticky="ew")
    reduction_value = tk.StringVar(value="2")
    face_choice = tk.StringVar()
    face_picker = ttk.Combobox(
        face_bar, textvariable=face_choice, state="readonly", width=24
    )
    model_bar = ttk.Frame(root, padding=8)
    model_bar.grid(row=4, column=0, sticky="ew")
    model_choice = tk.StringVar(value="Select a model")
    ttk.Label(model_bar, text="SR model").pack(side="left")
    model_picker = ttk.Combobox(
        model_bar, textvariable=model_choice, state="readonly", width=64
    )
    model_picker.pack(side="left", padx=6)
    ttk.Label(root, textvariable=status, padding=(8, 0, 8, 8)).grid(row=6, sticky="w")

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
    detections = ()
    crop_plan = crop_image = None
    checkpoint = None
    checkpoints = []

    def draw(image):
        """Fit the image to the canvas while retaining source-to-display coordinates"""
        nonlocal rendered, layout
        width, height = max(1, canvas.winfo_width()), max(1, canvas.winfo_height())
        scale = min(
            width / image.width, height / image.height, 6.0 if mode == "crop" else 2.0
        )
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

        if mode == "photo":

            def mapped(x, y):
                """Map one source-space overlay point into canvas coordinates"""
                return (
                    left + x * size[0] / image.width,
                    top + y * size[1] / image.height,
                )

            for index, face in enumerate(detections, 1):
                x, y, w, h = face.box
                canvas.create_rectangle(
                    *mapped(x, y), *mapped(x + w, y + h), outline="#ffb45b"
                )
                canvas.create_text(
                    *mapped(x, y), text=str(index), anchor="sw", fill="#ffb45b"
                )
                for x, y in face.landmarks:
                    px, py = mapped(x, y)
                    canvas.create_oval(
                        px - 2, py - 2, px + 2, py + 2, fill="#ffb45b", outline=""
                    )
            if crop_plan is not None:
                points = [
                    value for x, y in crop_plan.corners() for value in mapped(x, y)
                ]
                canvas.create_polygon(*points, fill="", outline="#60eac4", width=2)

    def show(next_mode):
        """Switch the displayed view and reset preview measurement when returning to live"""
        nonlocal mode, shown_frame, rate, performance, anchor
        mode = next_mode
        anchor = None
        image = {"photo": source, "result": enhanced, "crop": crop_image}.get(mode)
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
        """List ports and preselect a uniquely recognized OpenMV without opening it"""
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
        """Start one preview worker or request that the existing worker disconnect"""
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
        """Load an oriented photo and clear selections and results from the previous image"""
        nonlocal source, enhanced, selection, anchor, detections, crop_plan, crop_image
        with Image.open(path) as image:
            source = ImageOps.exif_transpose(image).convert("RGB")
        enhanced = selection = anchor = crop_plan = crop_image = None
        detections = ()
        face_picker.configure(values=())
        face_choice.set("")
        show("photo")
        status.set(f"{Path(path).name} · {source.width}×{source.height}")

    def take():
        """Save the exact JPEG belonging to the displayed live frame under a new filename"""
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
        """Ask for a JPEG or PNG file and load it as the new source"""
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
        """Convert a mouse position into bounded original-photo pixel coordinates"""
        left, top, width, height = layout
        x = round((event.x - left) * source.width / width)
        y = round((event.y - top) * source.height / height)
        return max(0, min(source.width, x)), max(0, min(source.height, y))

    def start_selection(event):
        """Begin a manual crop only while the original photo is editable"""
        nonlocal anchor, detections, crop_plan, crop_image
        if mode == "photo" and source is not None and layout and not busy:
            detections = ()
            crop_plan = crop_image = None
            face_picker.configure(values=())
            face_choice.set("")
            anchor = point(event)

    def resize_selection(event):
        """Update the rectangle in source pixels as the mouse moves"""
        nonlocal selection
        if anchor is not None and mode == "photo" and not busy:
            x, y = point(event)
            left, top = min(anchor[0], x), min(anchor[1], y)
            w, h = abs(x - anchor[0]), abs(y - anchor[1])
            selection = (left, top, w, h) if w and h else None
            draw(source)

    def finish_selection(event):
        """Convert the completed rectangle into a square face crop plan"""
        nonlocal anchor, crop_plan, crop_image
        resize_selection(event)
        anchor = None
        if selection and not busy:
            try:
                crop_plan = crop_from_rectangle(selection)
                crop_image = None
                draw(source)
                status.set("Manual square prepared; Face crop previews its 64×64 input")
            except ValueError as error:
                status.set(str(error))

    def submit(kind, function):
        """Run one slow operation off the GUI thread and return its result through the queue"""
        nonlocal busy
        if busy:
            return
        busy = True
        face_picker.configure(state="disabled")
        model_picker.configure(state="disabled")

        def work():
            """Publish either the worker result or its error for the GUI to consume"""
            try:
                result.put((kind, function(), None))
            except Exception as error:
                result.put((kind, None, str(error)))

        Thread(target=work, daemon=True).start()

    def select_face(_=None):
        """Build the aligned crop for the chosen detection and clear manual selection"""
        nonlocal crop_plan, crop_image, selection
        if busy:
            return
        index = face_picker.current()
        if not 0 <= index < len(detections):
            return
        try:
            crop_plan = crop_from_face(detections[index])
            crop_image = None
            selection = None
            show("photo")
            side = 2 * sum(value * value for value in crop_plan.axis) ** 0.5
            status.set(
                f"Face {index + 1} selected · {side:.1f}-pixel square → 64×64 input"
            )
        except ValueError as error:
            crop_plan = crop_image = None
            messagebox.showerror("Alignment failed", str(error), parent=root)

    def detect():
        """Find faces in the opened photo without blocking preview or GUI events"""
        if busy or source is None:
            return
        image = source
        status.set("Detecting faces in the opened photo")
        submit("detect", lambda: detect_faces(image, face_model))

    def show_crop():
        """Display the exact 64-square sample that aligned C16 will receive"""
        nonlocal crop_image
        if busy or source is None or crop_plan is None:
            status.set("Detect and select a face, or draw a manual box first")
            return
        try:
            crop_image = crop_plan.sample(source, 64)
            show("crop")
            status.set(
                "Actual 64×64 CNN input · reflected border where the crop leaves the photo"
            )
        except Exception as error:
            messagebox.showerror("Crop preview failed", str(error), parent=root)

    def upscale(neural, aligned=False):
        """Run bicubic, native C16 tiling or aligned C16 on the opened photo"""
        if busy or source is None:
            return
        if aligned:
            if crop_plan is None:
                status.set("Detect and select a face, or draw a manual box first")
                return
            image, crop = source, crop_plan
            status.set("Upscaling the aligned face with C16")
            submit("upscale", lambda: upscale_aligned_photo(image, crop, device=device))
            return
        if neural and selection is None:
            show("photo")
            status.set("Drag a box for native C16; use Aligned C16 for a detected face")
            return
        image, roi = source, selection if neural else None
        status.set("Upscaling selected photo")
        submit("upscale", lambda: upscale_photo(image, roi, device=device))

    def select_model(_=None):
        """Use the selected library file for both existing desktop review actions"""
        nonlocal checkpoint
        index = model_picker.current()
        checkpoint = checkpoints[index] if 0 <= index < len(checkpoints) else None
        if checkpoint is not None:
            status.set(f"Selected SR model: {checkpoint.name}")

    def compare_reconstruction():
        """Confirm the chosen reduction and compare both reconstructions at original crop size"""
        if busy:
            return
        if source is None or crop_plan is None:
            status.set("Open a photo, then detect/select a face or draw a box")
            return
        if checkpoint is None:
            status.set("Select an SR model from the drop-down first")
            return
        weights = checkpoint
        from tinysr.evaluation.reconstruction import (
            reference_crop,
            save_comparison,
            export_metrics,
            input_side,
        )
        from tinysr.models.face_inference import load_predictor

        image, crop = source, crop_plan
        reduction = float(reduction_value.get())
        try:
            reference, _ = reference_crop(image, crop)
        except ValueError as error:
            messagebox.showerror("Invalid reference crop", str(error), parent=root)
            return
        # confirm the destructive reduction explicitly, while preserving the original photo
        if not messagebox.askokcancel(
            "Reduce and restore crop",
            f"Take an unrotated {reference.width}x{reference.height} crop and reduce it to "
            f"{input_side(reference.width, reduction)}x{input_side(reference.width, reduction)} "
            f"({reduction:g}x reduction). Compare bicubic and FaceSR against "
            "the original crop. Model output is resized to the reference dimensions. Save private results under work/reconstruction. "
            "This is desktop processing; the original photo is preserved.",
            parent=root,
        ):
            return
        status.set("Loading FaceSR and reconstructing the deliberately reduced crop")

        def process():
            """Load the chosen model and save private comparison images in a new numbered folder"""
            predict, identity = load_predictor(weights, device)
            number = 1
            while (
                directory := Path("work/reconstruction") / f"review_{number:04}"
            ).exists():
                number += 1
            sheet, metrics = save_comparison(
                directory / "local_only" / "sample_001",
                image,
                crop,
                predict,
                identity,
                reduction=reduction,
            )
            export_metrics(
                directory, [{"sample": "sample_001", **metrics}], reduction=reduction
            )
            return sheet, directory

        submit("reconstruction", process)

    def full_output_review():
        """Enlarge the original crop without deliberately reducing its input"""
        if busy:
            return
        if source is None or crop_plan is None:
            status.set("Open a photo and select a face or draw a box first")
            return
        if checkpoint is None:
            status.set("Select an SR model from the drop-down first")
            return
        weights = checkpoint
        from tinysr.evaluation.campaign_review import selected_review

        # capture the selection before the background operation starts
        image, crop = source, crop_plan
        status.set(
            "Enlarging the original crop on this computer without reducing it first"
        )

        def process():
            """Load the chosen model and save private comparison images in a new numbered folder"""
            number = 1
            while (
                directory := Path("work/campaign_reviews") / f"review_{number:04}"
            ).exists():
                number += 1
            return selected_review(
                image, crop, weights, directory, device, enlarge_only=True
            )

        submit("enlargement", process)

    def save_result():
        """Ask for a PNG destination and save the current result"""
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
        """Present fresh frames and finished worker results on the Tk thread"""
        nonlocal preview, shown_frame, busy, enhanced, benchmark, last_phase
        nonlocal detections, crop_plan, crop_image, selection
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
                            saved = save_benchmark(benchmark, report)
                            status.set(
                                f"Benchmark saved: {saved} · {report['displayed_fps']:.2f} FPS"
                            )
                        except OSError as error:
                            status.set(f"Benchmark save failed: {error}")
                        benchmark = None
        else:
            fps_text.set("")
        try:
            kind, payload, error = result.get_nowait()
        except Empty:
            pass
        else:
            busy = False
            face_picker.configure(state="readonly")
            model_picker.configure(state="readonly")
            if error:
                messagebox.showerror(
                    "Face detection failed" if kind == "detect" else "Upscale failed",
                    error,
                    parent=root,
                )
                status.set(
                    "Face detection failed" if kind == "detect" else "Upscale failed"
                )
            elif kind == "detect":
                detections = payload
                crop_plan = crop_image = selection = None
                face_picker.configure(
                    values=tuple(
                        f"Face {i} · score {face.confidence:.2f}"
                        for i, face in enumerate(detections, 1)
                    )
                )
                face_choice.set("")
                show("photo")
                if len(detections) == 1:
                    face_picker.current(0)
                    select_face()
                else:
                    status.set(
                        "Choose a face from the list"
                        if detections
                        else "No face found; draw a manual box or keep bicubic"
                    )
            elif kind in ("reconstruction", "enlargement"):
                enhanced, directory = payload
                show("result")
                status.set(
                    f"{'Crop enlargement' if kind == 'enlargement' else 'Reduction and restoration'} "
                    f"saved: {directory} (full-size PNGs in local_only)"
                )
            else:
                enhanced = payload
                show("result")
                status.set(f"Upscaled photo · {payload.width}×{payload.height}")
        root.after(10, poll)

    def close():
        """Request preview shutdown before allowing the GUI loop to exit"""
        nonlocal closing
        closing = True
        if preview:
            preview.stop.set()

    def redraw(_):
        """Refit the current still image after a canvas resize"""
        image = {"photo": source, "result": enhanced, "crop": crop_image}.get(mode)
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
    ttk.Button(face_bar, text="Detect faces", command=detect).pack(side="left")
    face_picker.pack(side="left", padx=6)
    face_picker.bind("<<ComboboxSelected>>", select_face)
    ttk.Button(face_bar, text="Face crop", command=show_crop).pack(side="left", padx=6)
    ttk.Button(
        face_bar, text="Aligned C16 4×", command=lambda: upscale(True, aligned=True)
    ).pack(side="left")
    model_picker.bind("<<ComboboxSelected>>", select_model)
    comparison_bar = ttk.Frame(root, padding=8)
    comparison_bar.grid(row=5, column=0, sticky="ew")
    ttk.Label(comparison_bar, text="Test reduction (width and height)").pack(
        side="left"
    )
    ttk.Combobox(
        comparison_bar,
        textvariable=reduction_value,
        values=("1.25", "1.5", "2", "3", "4", "8"),
        state="readonly",
        width=6,
    ).pack(side="left", padx=6)
    ttk.Button(
        comparison_bar, text="Reduce and restore crop", command=compare_reconstruction
    ).pack(side="left")
    ttk.Button(
        comparison_bar, text="Enlarge original crop", command=full_output_review
    ).pack(side="left", padx=6)
    canvas.bind("<ButtonPress-1>", start_selection)
    canvas.bind("<B1-Motion>", resize_selection)
    canvas.bind("<ButtonRelease-1>", finish_selection)
    canvas.bind("<Configure>", redraw)
    root.protocol("WM_DELETE_WINDOW", close)
    checkpoints = library_models()
    model_picker.configure(values=tuple(path.name for path in checkpoints))
    if not checkpoints:
        model_choice.set("No models in models/library/")
    root.after(10, poll)
    if port:
        root.after_idle(connect)
    root.mainloop()
