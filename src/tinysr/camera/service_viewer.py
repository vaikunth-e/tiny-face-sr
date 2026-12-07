"""Camera mode for the existing viewer entry point; all processing stays on the board"""

from contextlib import ExitStack
from pathlib import Path
from queue import Empty, Queue, SimpleQueue
from threading import Event, Thread
from time import monotonic

from .service import CameraClient
from .tiled_viewer import GAN_MODEL, computer_results, read_result, run_job, square_roi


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
            with ExitStack() as connections:
                client = connections.enter_context(CameraClient(port, timeout=600))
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
                            value["computer"] = computer_results()
                        elif kind == "upscale_gan":
                            client.close()
                            try:
                                value = run_job(
                                    port,
                                    arguments["photo"],
                                    arguments["roi"],
                                    self.stop,
                                    lambda text: self.results.put(
                                        ("progress", text, None)
                                    ),
                                )
                            except Exception as job_error:
                                if not self.stop.is_set():
                                    try:
                                        client = connections.enter_context(
                                            CameraClient(port, timeout=600)
                                        )
                                    except Exception as connection_error:
                                        raise RuntimeError(
                                            f"{job_error}. Resident connection also failed: {connection_error}"
                                        ) from job_error
                                raise
                            else:
                                if not self.stop.is_set():
                                    client = connections.enter_context(
                                        CameraClient(port, timeout=600)
                                    )
                        elif kind == "open" and arguments["group"] == "computer":
                            value = read_result(arguments["name"])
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


class CameraViewer:
    """Keep the familiar photo-viewer layout while commands execute on the board"""

    def __init__(self, root, port=None, benchmark=None):
        import tkinter as tk
        from tkinter import ttk

        from .viewer import FrameRate, PreviewBenchmark

        self.root, self.benchmark = root, benchmark
        self.worker = None
        self.connected = self.busy = self.closing = False
        self.image = self.rendered = self.layout = self.selection = self.anchor = None
        self.original = self.result = None
        self.mode = "live"
        self.frame_number = 0
        self.rate, self.performance = FrameRate(), PreviewBenchmark()
        self.browser = None
        self.trees = {}
        self.files = {
            group: [] for group in ("photos", "results", "models", "computer")
        }
        self.refresh_after_open = False
        root.title("TinySR Camera")
        root.minsize(820, 600)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        bar = ttk.Frame(root, padding=8)
        bar.grid(row=0, sticky="ew")
        self.port = tk.StringVar(value=port or "")
        self.status = tk.StringVar(value="Disconnected")
        self.fps = tk.StringVar()
        self.model = tk.StringVar()
        ttk.Label(bar, text="Port").pack(side="left")
        self.ports = ttk.Combobox(bar, textvariable=self.port, width=10)
        self.ports.pack(side="left", padx=6)
        self.connect_button = ttk.Button(bar, text="Connect", command=self.connect)
        self.connect_button.pack(side="left")
        self.scan_button = ttk.Button(bar, text="Rescan", command=self.scan)
        self.scan_button.pack(side="left", padx=6)
        self.live_button = ttk.Button(bar, text="Live", command=self.live)
        self.live_button.pack(side="left")
        self.take_button = ttk.Button(
            bar, text="Take photo", command=lambda: self.command("capture")
        )
        self.take_button.pack(side="left", padx=6)
        self.open_button = ttk.Button(bar, text="Open photo", command=self.browse)
        self.open_button.pack(side="left")
        ttk.Label(bar, textvariable=self.fps).pack(side="right")
        self.ports.bind("<Return>", lambda _: self.connect())
        self.canvas = tk.Canvas(root, background="#161d28", highlightthickness=0)
        self.canvas.grid(row=1, sticky="nsew", padx=8)
        footer = ttk.Frame(root, padding=8)
        footer.grid(row=2, sticky="ew")
        self.original_button = ttk.Button(
            footer, text="Original", command=lambda: self.show("photo")
        )
        self.original_button.pack(side="left")
        self.result_button = ttk.Button(
            footer, text="Result", command=lambda: self.show("result")
        )
        self.result_button.pack(side="left", padx=6)
        self.select_button = ttk.Button(
            footer, text="Select face", command=self.select_face
        )
        self.select_button.pack(side="left")
        ttk.Label(footer, text="Model").pack(side="left", padx=(16, 6))
        self.models = ttk.Combobox(
            footer, textvariable=self.model, state="readonly", width=24
        )
        self.models.pack(side="left")
        self.models.bind("<<ComboboxSelected>>", lambda _: self.update_controls())
        self.upscale_button = ttk.Button(
            footer, text="Upscale face", command=self.upscale
        )
        self.upscale_button.pack(side="left", padx=6)
        ttk.Label(root, textvariable=self.status, padding=(8, 0, 8, 8)).grid(
            row=3, sticky="w"
        )
        self.canvas.bind("<ButtonPress-1>", self.begin)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.finish)
        self.canvas.bind(
            "<Configure>", lambda _: self.draw(self.image) if self.image else None
        )
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.scan()
        self.update_controls()
        root.after(10, self.poll)
        # connect automatically only when a port was specified or one camera is recognized
        if self.port.get() and (port or self.port.get() in self.candidates):
            root.after_idle(self.connect)

    def update_controls(self):
        """Enable only actions that can operate on the current connection and image"""
        idle = self.connected and not self.busy and not self.closing
        for button in (self.live_button, self.take_button, self.open_button):
            button.configure(state="normal" if idle else "disabled")
        for button, available in (
            (self.original_button, self.original),
            (self.result_button, self.result),
        ):
            button.configure(
                state=(
                    "normal"
                    if available and not self.busy and not self.closing
                    else "disabled"
                )
            )
        photo = idle and self.mode == "photo" and self.original is not None
        self.select_button.configure(state="normal" if photo else "disabled")
        selected = self.selection and min(self.selection[2:]) > 0
        self.upscale_button.configure(
            state="normal" if photo and selected and self.model.get() else "disabled"
        )
        self.models.configure(
            state="readonly" if idle and self.files["models"] else "disabled"
        )
        self.ports.configure(state="disabled" if self.worker else "normal")
        self.scan_button.configure(state="disabled" if self.worker else "normal")
        if self.browser and self.browser.winfo_exists():
            chosen = self.browser_selection()
            self.browser_open.configure(
                state="normal" if idle and chosen else "disabled"
            )
            self.browser_refresh.configure(state="normal" if idle else "disabled")

    def scan(self):
        from .viewer import discover_ports

        self.candidates = set()
        try:
            found, self.candidates = discover_ports()
            self.ports.configure(values=found)
            if self.port.get() not in found and len(self.candidates) == 1:
                self.port.set(next(iter(self.candidates)))
        except Exception as error:
            self.status.set(str(error))

    def connect(self):
        if self.closing:
            return
        if self.worker:
            self.worker.stop.set()
            self.connected = False
            self.connect_button.configure(state="disabled", text="Disconnecting…")
            self.status.set("Disconnecting")
            self.update_controls()
            return
        self.scan()
        if not self.port.get():
            self.status.set("No camera selected")
            return
        # discard images and counters from the previous camera connection
        self.original = self.result = None
        self.files = {
            group: [] for group in ("photos", "results", "models", "computer")
        }
        self.live()
        self.connected, self.busy = False, True
        self.worker = CameraWorker(self.port.get())
        self.connect_button.configure(text="Connecting…")
        self.status.set("Connecting")
        self.update_controls()

    def command(self, kind, **arguments):
        if not self.connected or not self.worker or self.busy or self.closing:
            return False
        self.busy = True
        self.worker.commands.put((kind, arguments))
        self.status.set(
            {
                "capture": "Saving photo…",
                "upscale": "Upscaling…",
                "upscale_gan": "Starting camera GAN…",
                "open": "Opening photo…",
                "refresh": "Reading camera files…",
            }[kind]
        )
        self.update_controls()
        return True

    def live(self):
        from .viewer import FrameRate, PreviewBenchmark

        self.mode = "live"
        self.image = self.selection = self.anchor = None
        self.frame_number = 0
        self.rate, self.performance = FrameRate(), PreviewBenchmark()
        if self.worker:
            self.worker.live.set()
        self.canvas.configure(cursor="")
        self.update_controls()

    def show(self, mode):
        entry = self.original if mode == "photo" else self.result
        if not entry:
            return
        self.mode, self.image = mode, entry[1]
        if self.worker:
            self.worker.live.clear()
        self.fps.set("")
        self.canvas.configure(cursor="crosshair" if mode == "photo" else "")
        self.draw(self.image)
        self.status.set(f"{entry[0]} · {self.image.width}×{self.image.height}")
        self.update_controls()

    def browse(self):
        import tkinter as tk
        from tkinter import ttk

        if self.browser and self.browser.winfo_exists():
            self.browser.lift()
            return
        self.browser = tk.Toplevel(self.root)
        self.browser.title("Camera photos")
        self.browser.geometry("520x380")
        self.browser.transient(self.root)
        self.browser.columnconfigure(0, weight=1)
        self.browser.rowconfigure(0, weight=1)
        self.tabs = ttk.Notebook(self.browser)
        self.tabs.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        self.trees = {}
        for group, title in (
            ("photos", "Camera photos"),
            ("results", "Camera results"),
            ("computer", "Computer results"),
        ):
            panel = ttk.Frame(self.tabs)
            panel.columnconfigure(0, weight=1)
            panel.rowconfigure(0, weight=1)
            tree = ttk.Treeview(panel, show="tree", selectmode="browse")
            tree.column("#0", width=420)
            tree.grid(row=0, column=0, sticky="nsew")
            scrollbar = ttk.Scrollbar(panel, orient="vertical", command=tree.yview)
            scrollbar.grid(row=0, column=1, sticky="ns")
            tree.configure(yscrollcommand=scrollbar.set)
            tree.bind("<<TreeviewSelect>>", lambda _: self.update_controls())
            tree.bind("<Double-1>", lambda _: self.open_selected())
            tree.bind("<Return>", lambda _: self.open_selected())
            self.tabs.add(panel, text=title)
            self.trees[group] = tree
        self.tabs.bind("<<NotebookTabChanged>>", lambda _: self.update_controls())
        bar = ttk.Frame(self.browser, padding=(8, 0, 8, 8))
        bar.grid(row=1, column=0, sticky="ew")
        self.browser_refresh = ttk.Button(
            bar, text="Refresh", command=lambda: self.command("refresh")
        )
        self.browser_refresh.pack(side="left")
        self.browser_open = ttk.Button(bar, text="Open", command=self.open_selected)
        self.browser_open.pack(side="right")
        self.populate_browser()
        self.command("refresh")
        self.update_controls()

    def populate_browser(self):
        if not self.browser or not self.browser.winfo_exists():
            return
        for group, tree in self.trees.items():
            selected = tree.selection()
            children = tree.get_children()
            if children:
                tree.delete(*children)
            for name in self.files[group]:
                tree.insert("", "end", iid=name, text=name)
            if selected and selected[0] in self.files[group]:
                tree.selection_set(selected[0])
            titles = {
                "photos": "Camera photos",
                "results": "Camera results",
                "computer": "Computer results",
            }
            self.tabs.tab(
                tree.master, text=f"{titles[group]} ({len(self.files[group])})"
            )
        self.update_controls()

    def browser_selection(self):
        group = ("photos", "results", "computer")[self.tabs.index(self.tabs.select())]
        names = self.trees[group].selection()
        return (group, names[0]) if names else None

    def open_selected(self):
        selected = self.browser_selection()
        if selected and self.open_photo(*selected):
            self.browser.destroy()
            self.browser = None

    def open_photo(self, group, name):
        if self.command("open", group=group, name=name):
            self.worker.live.clear()
            return True
        return False

    def select_face(self):
        self.selection = self.anchor = None
        self.canvas.configure(cursor="crosshair")
        self.draw(self.image)
        self.canvas.focus_set()
        self.update_controls()

    def upscale(self):
        if (
            self.original
            and self.mode == "photo"
            and self.selection
            and min(self.selection[2:]) > 0
        ):
            if self.model.get() == GAN_MODEL:
                try:
                    x, y, side = square_roi(self.selection, self.original[1].size)
                except ValueError as error:
                    self.status.set(str(error))
                    return
                self.selection = (x, y, side, side)
                self.draw(self.image)
                self.worker.live.clear()
                self.command(
                    "upscale_gan",
                    photo=self.original[0].split("/", 1)[1],
                    roi=(x, y, side),
                )
                return
            self.command(
                "upscale",
                photo=self.original[0].split("/", 1)[1],
                model=self.model.get(),
                roi=list(self.selection),
            )

    def point(self, event):
        left, top, width, height = self.layout
        return (
            max(
                0,
                min(
                    self.image.width, round((event.x - left) * self.image.width / width)
                ),
            ),
            max(
                0,
                min(
                    self.image.height,
                    round((event.y - top) * self.image.height / height),
                ),
            ),
        )

    def begin(self, event):
        if self.mode == "photo" and self.image and self.layout and not self.busy:
            self.anchor, self.selection = self.point(event), None

    def drag(self, event):
        if self.anchor is not None and not self.busy:
            x, y = self.point(event)
            self.selection = (
                min(x, self.anchor[0]),
                min(y, self.anchor[1]),
                abs(x - self.anchor[0]),
                abs(y - self.anchor[1]),
            )
            self.draw(self.image)

    def finish(self, event):
        self.drag(event)
        self.anchor = None
        self.update_controls()
        if self.selection:
            self.status.set(f"Selected face · {self.selection[2]}×{self.selection[3]}")

    def draw(self, current):
        from PIL import ImageTk

        if current is None:
            return
        # retain source coordinates while fitting the displayed image to the window
        factor = min(
            max(1, self.canvas.winfo_width()) / current.width,
            max(1, self.canvas.winfo_height()) / current.height,
        )
        width, height = (
            max(1, round(current.width * factor)),
            max(1, round(current.height * factor)),
        )
        left, top = (
            (self.canvas.winfo_width() - width) // 2,
            (self.canvas.winfo_height() - height) // 2,
        )
        self.layout = left, top, width, height
        self.rendered = ImageTk.PhotoImage(current.resize((width, height)))
        self.canvas.delete("all")
        self.canvas.create_image(left, top, anchor="nw", image=self.rendered)
        if self.mode == "photo" and self.selection:
            x, y, w, h = self.selection
            self.canvas.create_rectangle(
                left + x * factor,
                top + y * factor,
                left + (x + w) * factor,
                top + (y + h) * factor,
                outline="#60eac4",
                width=2,
            )

    def handle(self, kind, value, error):
        """Apply a worker reply on the Tk thread and show saved images automatically"""
        if kind == "progress":
            self.status.set(value)
            return
        self.busy = False
        if error:
            from tkinter import messagebox

            self.status.set(error)
            self.refresh_after_open = False
            messagebox.showerror("Camera command failed", error, parent=self.root)
        elif kind == "connected":
            self.connected = True
            self.connect_button.configure(text="Disconnect")
            self.command("refresh")
        elif kind == "refresh":
            self.files = value
            value["models"] = [*value["models"], GAN_MODEL]
            self.models.configure(values=value["models"])
            if self.model.get() not in value["models"]:
                self.model.set(value["models"][0] if value["models"] else "")
            self.populate_browser()
            self.status.set(
                f"{len(value['photos'])} photos · {len(value['results'])} results"
            )
        elif kind == "open":
            name, image = value
            self.selection = self.anchor = None
            if name.startswith("photos/"):
                self.original, self.result = (name, image), None
                self.show("photo")
            else:
                # an independently opened result must not inherit an unrelated original
                if not self.refresh_after_open:
                    self.original = None
                self.result = (name, image)
                self.show("result")
            if self.refresh_after_open:
                self.refresh_after_open = False
                self.command("refresh")
        elif kind == "upscale_gan":
            name, image = value
            self.result = ("computer/" + name, image)
            self.selection = self.anchor = None
            self.show("result")
            self.status.set(
                "Saved on computer: " + str(Path("work/camera_gan_results") / name)
            )
            self.command("refresh")
        elif kind in ("capture", "upscale"):
            self.refresh_after_open = True
            self.open_photo(value["group"], value["name"])
        self.update_controls()

    def poll(self):
        if self.worker:
            # process queued state changes before presenting the latest preview
            while True:
                try:
                    reply = self.worker.results.get_nowait()
                except Empty:
                    break
                if not self.closing:
                    self.handle(*reply)
            if (
                self.mode == "live"
                and self.worker.latest
                and not self.busy
                and not self.closing
            ):
                number, current = self.worker.latest
                if number != self.frame_number:
                    self.frame_number = number
                    self.draw(current)
                    now = monotonic()
                    self.fps.set(f"{self.rate.record(now):.1f} FPS")
                    if self.benchmark is not None:
                        report = self.performance.record(now, number)
                        if report is not None:
                            from .viewer import save_benchmark

                            report["backend"] = "camera"
                            try:
                                saved = save_benchmark(self.benchmark, report)
                                print(f"Benchmark saved: {saved}", flush=True)
                            except OSError as error:
                                self.status.set(f"Benchmark save failed: {error}")
                            self.benchmark = None
            if not self.worker.thread.is_alive() and self.worker.results.empty():
                self.worker = None
                self.connected = self.busy = False
                self.connect_button.configure(text="Connect", state="normal")
                if self.status.get() == "Disconnecting":
                    self.status.set("Disconnected")
                self.fps.set("")
                self.update_controls()
        if self.closing and self.worker is None:
            self.root.destroy()
            return
        self.root.after(10, self.poll)

    def close(self):
        # wait asynchronously for the worker to release USB before closing the window
        self.closing = True
        if self.worker:
            self.worker.stop.set()
        self.status.set("Closing")
        self.update_controls()


def launch(port=None, *, benchmark=None):
    """Open the camera-backed version of the familiar photo viewer"""
    import tkinter as tk

    root = tk.Tk()
    CameraViewer(root, port, benchmark)
    root.mainloop()
