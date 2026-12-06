# Camera-owned application

This is the first resident-camera implementation. Its storage rules and USB protocol have automated desktop tests. Booting, C16 execution and preview speed still need an RT1062 test. Keep the desktop viewer as the default until those tests pass.

## Prepare the files

From the repository root:

```powershell
.venv/Scripts/python.exe -m tinysr camera prepare-app --output work/camera_app
```

This writes files on the computer only. It does not connect to the camera or modify its storage. Choose a new output directory for each preparation; existing files are never overwritten.

The generated tree contains a boot-drive `main.py` and:

```text
TinyFaceSR/
  app/          Resident command loop and C16 runtime
  models/       c16-4x.tflite
  photos/       Original 320x240 RGB565 photographs saved as BMP
  results/      Separate 1280x960 C16 results saved as BMP
  config.json   Preview quality and optional autonomous capture
```

The C16 model is copied from the existing verified baseline. The generated C16 runtime reuses the maintained geometry and inference source. Desktop `.pt` files are not included: this application cannot execute them.

## Install and start

Use an SD card with enough free space for originals and results. One uncompressed result uses about 2.35 MiB. The small internal writable filesystem is unsuitable for a growing photo collection.

With the camera powered off, use a card reader to copy `TinyFaceSR` and `main.py` from the prepared directory to the card root. Preserve an existing `main.py` before replacing it. Eject the card, put it in the camera, and cold-reset or power-cycle the board. The boot file searches the supported camera mount locations for `TinyFaceSR/app`, then starts the service. A missing app produces an error rather than silently switching to desktop processing.

Do not edit the mounted camera drive while its application writes photos. The viewer reads camera files over USB serial commands instead. Close OpenMV IDE before connecting the viewer.

```powershell
.venv/Scripts/python.exe -m tinysr camera view --backend camera
```

Click **Connect / disconnect**. The viewer scans serial ports, selects the only recognized OpenMV when possible, or lets a port be chosen from the list. It sends `hello` and waits for the installed service. It does not stop the camera program or inject code. Closing the viewer closes its connection; the resident app remains on the camera.

The existing computer-processing viewer remains available:

```powershell
.venv/Scripts/python.exe -m tinysr camera view --backend desktop
```

This desktop mode retains the existing temporary preview script, local photo files, face detector and desktop model library. Its desktop GAN quality is not a measurement of the C16 camera model.

## Use camera mode

**Live** requests QVGA viewing JPEGs. **Take photo on camera** captures a new sensor frame and saves its RGB565 pixels as a BMP on the camera. The saved frame can be slightly later than the last preview frame displayed on the computer. The camera assigns a new sequence number; neither photos nor results are overwritten.

**Refresh files** lists camera `photos`, `results` and `models`. Choose a `photos/...` or `results/...` entry and click **Open camera file** to receive and display it. This does not copy it into the desktop photo directory. Choose the installed C16 model, draw a face rectangle on an opened original photo, then click **Upscale on camera**. C16 applies its existing tiled 4× correction inside that rectangle and uses ordinary bicubic enlargement outside it. A rectangle requiring more than 16 tiles is rejected. Select the newly saved `results/...` entry and click **Open camera file** to view it.

This mode has no automatic face detector yet. It accepts only the verified bundled C16 model, even if another `.tflite` file appears in the list. Renaming an incompatible model does not make it compatible. Preview pauses during inference; live video and still-photo SR are separate operations. A slow operation may continue on the camera after the viewer disconnects. Reconnect and refresh the files before retrying a capture whose reply was lost.

To measure camera-mode preview, remain in **Live** for 60 seconds and inspect the saved `displayed_fps` value:

```powershell
.venv/Scripts/python.exe -m tinysr camera view --backend camera --benchmark work/camera_service_fps.json
```

The command can be reused. If the report already exists, a new report uses `_001`, `_002` and so on before `.json`; earlier reports remain unchanged. The camera-mode viewer prints the saved path in the console. Omit `--benchmark` for normal use without a report.

The earlier desktop-preview result does not establish this mode's frame rate. The target remains more than 20 displayed FPS.

## Run without the viewer

The default configuration starts the service and waits for commands. For an autonomous capture test, edit the prepared `config.json` before installing it: set `capture_interval_ms` to `5000`. The camera will save a new photo roughly every five seconds even with no viewer attached. Set it back to `0` to disable automatic capture.

Set `auto_upscale` to `true` only when also supplying a suitable fixed `roi` as `[x, y, width, height]`. With that option enabled, each automatic capture also produces a C16 result. The fixed rectangle does not follow a moving face. Capture and inference run sequentially, so an expensive enlargement can make the interval longer than requested. This test needs an independent power source if USB is unplugged. Storage fills until capture fails; this version does not delete old images automatically. The service's `hello` reply reports the last autonomous-operation error.

Completed files become visible only after a temporary file is renamed. A failed write can leave a hidden partial file, which reserves its number but is not listed as a completed image. This prevents an interrupted BMP from being mistaken for a usable photo; it does not guarantee survival of filesystem damage from power loss.

## API and source

`CameraClient` in `camera/service.py` owns one serial connection. Its context manager checks the service version. `files(group)` lists names; `preview()` returns a Pillow image. `request()` sends `capture`, `read` or `upscale` and returns metadata plus payload bytes. Callers serialize requests; the GUI worker already does this. No network server, credentials, arbitrary code execution or file-upload command is added.

The resident client opens USB serial at 115200 to use the ordinary data stream. OpenMV reserves 921600 for its IDE/debug protocol, which cannot receive this application's JSON requests. The existing desktop USBDBG client continues to use that debug setting. The virtual serial setting does not set the USB bus's transfer speed; measure displayed FPS with the benchmark.

Each request is one JSON line with a sequence ID. Each reply has a `TSR1` JSON header, a byte count and a SHA-256 digest, followed by that many binary bytes. The host checks the ID, size limit and digest. A corrupt or incomplete transfer closes the connection so leftover bytes cannot become a later reply. Camera errors are reported as errors, not substituted images. SHA-256 detects transfer corruption; it is not authentication.

`device/openmv/service.py` implements storage and command dispatch without importing desktop packages. `service_boot.py` initializes the sensor and adapts OpenMV image operations. `camera/service_viewer.py` owns the Tk widgets and worker. The existing `camera view` command chooses the appropriate viewer mode. Training code and running cluster jobs are unchanged.

The RT1062 transport uses `sys.stdin.buffer` and `sys.stdout.buffer`, with `select.poll()` to check readiness. Its firmware does not provide the STM32-specific `pyb.USB_VCP` class. Reads consume only ready bytes because a larger console read can wait for the entire requested count. Binary output avoids newline conversion inside JPEG data. `micropython.kbd_intr(-1)` disables the console's Ctrl-C interrupt while the service owns the stream.

Before making camera mode the default, verify cold boot, preview FPS, capture/open/reconnect, C16 output, low-storage failure and operation without the viewer. Compare camera C16 output with the previous C16 path; compare any later compressed model against the accepted desktop GAN separately.
