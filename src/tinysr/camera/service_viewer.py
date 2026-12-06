"""Camera mode for the existing viewer entry point; all processing stays on the board"""

from queue import Empty, Queue, SimpleQueue
from threading import Event, Thread
from time import monotonic

from .service import CameraClient


class CameraWorker:
    """Own one serial client while the Tk thread handles input and draws images"""

    def __init__(self, port):
        self.stop = Event()
        self.live = Event()
        self.live.set()
        self.commands = Queue()
        self.results = SimpleQueue()
        self.latest = None
        self.thread = Thread(target=self.run, args=(port,), daemon=True)
        self.thread.start()

    def run(self, port):
        # serialize preview, capture and inference so replies cannot cross
        try:
            with CameraClient(port, timeout=600) as client:
                self.results.put(("connected", client.status, None))
                number = 0
                while not self.stop.is_set():
                    try:
                        kind, arguments = self.commands.get(
                            timeout=0.001 if self.live.is_set() else 0.05
                        )
                    except Empty:
                        if self.live.is_set():
                            number += 1
                            self.latest = (number, client.preview())
                        continue
                    try:
                        if kind == "refresh":
                            value = {
                                group: client.files(group)
                                for group in ("photos", "results", "models")
                            }
                        elif kind == "open":
                            _, payload = client.request("read", **arguments)
                            value = (
                                arguments["group"] + "/" + arguments["name"],
                                client.image(payload),
                            )
                        else:
                            value, _ = client.request(kind, **arguments)
                    except Exception as error:
                        self.results.put((kind, None, str(error)))
                        if client.closed:
                            break
                    else:
                        self.results.put((kind, value, None))
        except Exception as error:
            self.results.put(("connection", None, str(error)))


def launch(port=None, *, benchmark=None):
    """Show camera files and send capture or C16 commands without desktop inference"""
    import json
    import tkinter as tk
    from tkinter import messagebox, ttk
    from PIL import ImageTk

    from .viewer import discover_ports, FrameRate, PreviewBenchmark

    root = tk.Tk()
    root.title("TinySR Camera — camera processing")
    root.minsize(820, 600)
    root.columnconfigure(0, weight=1)
    root.rowconfigure(1, weight=1)
    controls = ttk.Frame(root, padding=8)
    controls.grid(row=0, sticky="ew")
    port_value = tk.StringVar(value=port or "")
    ports = ttk.Combobox(controls, textvariable=port_value, width=12)
    ports.pack(side="left")
    status = tk.StringVar(
        value="Connect to the TinyFaceSR app already installed on the camera"
    )
    canvas = tk.Canvas(root, background="#161d28")
    canvas.grid(row=1, sticky="nsew")
    files_bar = ttk.Frame(root, padding=8)
    files_bar.grid(row=2, sticky="ew")
    photo_choice, model_choice = tk.StringVar(), tk.StringVar()
    photos = ttk.Combobox(
        files_bar, textvariable=photo_choice, state="readonly", width=34
    )
    photos.pack(side="left")
    models = ttk.Combobox(
        files_bar, textvariable=model_choice, state="readonly", width=24
    )
    models.pack(side="left", padx=6)
    ttk.Label(
        root,
        text="Draw a rectangle on an opened camera photo, then click Upscale on camera",
        padding=8,
    ).grid(row=3, sticky="w")
    ttk.Label(root, textvariable=status, padding=8).grid(row=4, sticky="w")
    worker = image = rendered = layout = selection = anchor = None
    opened_name = None
    busy = False
    frame_number = 0
    rate, performance = FrameRate(), PreviewBenchmark()
    if benchmark is not None and benchmark.exists():
        root.destroy()
        raise FileExistsError("Choose a new benchmark report path")

    def draw(current):
        # retain source coordinates even when the window scales the viewing copy
        nonlocal rendered, layout
        factor = min(
            max(1, canvas.winfo_width()) / current.width,
            max(1, canvas.winfo_height()) / current.height,
        )
        width, height = max(1, round(current.width * factor)), max(
            1, round(current.height * factor)
        )
        left, top = (canvas.winfo_width() - width) // 2, (
            canvas.winfo_height() - height
        ) // 2
        layout = left, top, width, height
        rendered = ImageTk.PhotoImage(current.resize((width, height)))
        canvas.delete("all")
        canvas.create_image(left, top, anchor="nw", image=rendered)
        if selection:
            x, y, w, h = selection
            canvas.create_rectangle(
                left + x * factor,
                top + y * factor,
                left + (x + w) * factor,
                top + (y + h) * factor,
                outline="#60eac4",
                width=2,
            )

    def scan():
        try:
            found, candidates = discover_ports()
            ports.configure(values=found)
            if port_value.get() not in found and len(candidates) == 1:
                port_value.set(next(iter(candidates)))
        except Exception as error:
            status.set(str(error))

    def connect():
        nonlocal worker, busy
        if worker:
            worker.stop.set()
            status.set("Disconnecting viewer; the camera app keeps running")
            return
        scan()
        if not port_value.get():
            status.set("Select a camera port and click Connect")
            return
        busy = True
        worker = CameraWorker(port_value.get())
        status.set("Waiting for the installed camera app; no script is sent")

    def command(kind, **arguments):
        nonlocal busy
        if not worker or not worker.thread.is_alive() or busy:
            return
        busy = True
        worker.commands.put((kind, arguments))
        status.set(
            "Camera processing saved photo; preview pauses"
            if kind == "upscale"
            else "Waiting for camera " + kind
        )

    def live():
        nonlocal image, selection, anchor, rate, performance, opened_name
        image = selection = anchor = opened_name = None
        rate, performance = FrameRate(), PreviewBenchmark()
        if worker:
            worker.live.set()

    def open_photo():
        nonlocal selection, anchor
        chosen = photo_choice.get()
        if worker and chosen and "/" in chosen and not busy:
            group, name = chosen.split("/", 1)
            selection = anchor = None
            worker.live.clear()
            command("open", group=group, name=name)

    def upscale():
        chosen = photo_choice.get()
        if (
            chosen != opened_name
            or not chosen.startswith("photos/")
            or selection is None
            or image is None
        ):
            status.set("Open a camera photo and draw a face rectangle first")
            return
        if not model_choice.get():
            status.set("Select the installed C16 camera model")
            return
        command(
            "upscale",
            photo=chosen.split("/", 1)[1],
            model=model_choice.get(),
            roi=list(selection),
        )

    def point(event):
        left, top, width, height = layout
        return (
            max(0, min(image.width, round((event.x - left) * image.width / width))),
            max(0, min(image.height, round((event.y - top) * image.height / height))),
        )

    def begin(event):
        nonlocal anchor, selection
        if (
            image is not None
            and layout
            and not busy
            and photo_choice.get().startswith("photos/")
        ):
            anchor, selection = point(event), None

    def drag(event):
        nonlocal selection
        if anchor is not None and not busy:
            x, y = point(event)
            selection = (
                min(x, anchor[0]),
                min(y, anchor[1]),
                abs(x - anchor[0]),
                abs(y - anchor[1]),
            )
            draw(image)

    def finish(event):
        nonlocal anchor
        drag(event)
        anchor = None

    def poll():
        nonlocal worker, busy, image, selection, frame_number, benchmark, opened_name
        if worker:
            try:
                kind, value, error = worker.results.get_nowait()
            except Empty:
                pass
            else:
                busy = False
                if error:
                    status.set(error)
                    messagebox.showerror("Camera command failed", error, parent=root)
                elif kind == "connected":
                    status.set("Camera app found at " + value["root"])
                    command("refresh")
                elif kind == "refresh":
                    names = [
                        group + "/" + name
                        for group in ("photos", "results")
                        for name in value[group]
                    ]
                    photos.configure(values=names)
                    models.configure(values=value["models"])
                    if model_choice.get() not in value["models"]:
                        model_choice.set(value["models"][0] if value["models"] else "")
                    status.set(
                        "Camera files refreshed; %d photos and results" % len(names)
                    )
                elif kind == "open":
                    opened_name, image = value
                    selection = None
                    draw(image)
                    status.set(f"Camera file: {image.width}x{image.height} pixels")
                elif kind in ("capture", "upscale"):
                    photo_choice.set(value["group"] + "/" + value["name"])
                    status.set("Saved on camera: " + photo_choice.get())
                    command("refresh")
            if image is None and worker.latest and not busy:
                number, current = worker.latest
                if number != frame_number:
                    frame_number = number
                    draw(current)
                    now = monotonic()
                    status.set(
                        f"Camera-owned QVGA preview: {rate.record(now):.1f} displayed FPS"
                    )
                    if benchmark is not None:
                        report = performance.record(now, number)
                        if report is not None:
                            report["backend"] = "camera"
                            benchmark.parent.mkdir(parents=True, exist_ok=True)
                            try:
                                with benchmark.open("x", encoding="utf-8") as stream:
                                    json.dump(report, stream, indent=2)
                            except OSError as error:
                                messagebox.showerror(
                                    "Benchmark save failed", str(error), parent=root
                                )
                            benchmark = None
            if not worker.thread.is_alive() and worker.results.empty():
                worker = None
                busy = False
                status.set("Viewer disconnected; camera app was not stopped")
        root.after(10, poll)

    def close():
        if worker:
            worker.stop.set()
        root.destroy()

    for label, action in (
        ("Connect / disconnect", connect),
        ("Scan ports", scan),
        ("Live", live),
        ("Take photo on camera", lambda: command("capture")),
    ):
        ttk.Button(controls, text=label, command=action).pack(side="left", padx=4)
    for label, action in (
        ("Refresh files", lambda: command("refresh")),
        ("Open camera file", open_photo),
        ("Upscale on camera", upscale),
    ):
        ttk.Button(files_bar, text=label, command=action).pack(side="left", padx=4)
    canvas.bind("<ButtonPress-1>", begin)
    canvas.bind("<B1-Motion>", drag)
    canvas.bind("<ButtonRelease-1>", finish)
    canvas.bind("<Configure>", lambda _: draw(image) if image is not None else None)
    root.protocol("WM_DELETE_WINDOW", close)
    scan()
    root.after(10, poll)
    if port:
        root.after_idle(connect)
    root.mainloop()
