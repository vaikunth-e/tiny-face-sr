# Camera viewer

The viewer displays OpenMV QVGA video, saves full 320×240 JPEGs, and enlarges selected photos to 1280×960. Use it to capture new test scenes and inspect the 4× baseline on those exact captures. The viewer runs on the desktop. The existing `camera run` command runs the separate camera-owned C16 composition and produces the finished JPEG on the OpenMV.

## Connect and take photos

With the repository environment installed with the `camera` extra, close OpenMV IDE and run from the repository root in PowerShell.

```powershell
.venv/Scripts/python.exe -m tinysr camera view
```

Click **Connect**. If the port field is empty and Windows identifies one OpenMV serial port, the viewer selects it and connects. Otherwise select the camera port from the drop-down or type it in. **Refresh** updates the list after plugging in the camera. You can also pass `--port CAMERA_PORT` to connect at startup. The viewer reports when it is opening the port, waiting for the first frame, or receiving frames. If a connection fails, the dialog shows the stage and the underlying error. Close the dialog before retrying.

Tkinter is part of the standard Windows Python installer and may be a separate system package on Linux. The preview, capture and bicubic mode use the base image dependencies and camera connection. The C16 action additionally uses the existing PyTorch environment and bundled C16 checkpoint; `--device auto` selects CUDA when available and otherwise CPU.

Click **Take photo** to save the exact displayed frame under `work/camera_photos/` as `photo_0001.jpg`, or select another folder with `--photos`. The saved file contains the camera JPEG bytes before display resizing. **Open photo** opens a saved JPEG or PNG and defaults to the capture folder. Feed saved QVGA images directly to the [saved-scene workflow](../README.md#3-compare-saved-camera-scenes). To return to capture, click **Live**.

## Upscale and compare

1. Open a 320×240 original. For the bicubic control choose **Bicubic 4×**.
2. For face-aware processing, drag a rectangle around the face on the original and click **Face C16 4×**. The same native 64-pixel tiles, residual units and boundary fade as the existing desktop comparison are used. The rest of the output retains the bicubic background.
3. Switch between **Original** and **Result**. **Save result** exports a new PNG at the requested destination. Capture and upscaling run on the local machine. The original file stays available for repeatable comparisons.

## Measure the live preview

```powershell
.venv/Scripts/python.exe -m tinysr camera view --port CAMERA_PORT `
    --benchmark work/camera_preview_fps.json
```

Leave **Live** visible for 60 seconds after the first frame under typical lighting, with something moving in the scene. Switching away from Live or reconnecting restarts the measurement. The report is written to a new JSON file and includes displayed FPS, USB-received FPS, and the longest gap between displayed frames. It contains no image data, device identifier or environment inventory. The acceptance target is **greater than 20 displayed FPS** at native QVGA. Check a second run while saving several photos, and confirm that unplugging and reconnecting recovers the preview. Actual throughput on the supported hardware is pending measurement.

The camera runs a temporary capture loop and serves its JPEG framebuffer over USBDBG. A worker reads and decodes each frame. The GUI takes the most recent complete frame, so a slow GUI cannot build up a queue of old images. Displayed FPS counts only successive frames handed to the canvas. If received FPS is low, measure camera capture cadence, JPEG size and USB transfer times first. If received FPS is high and displayed FPS is low, profile the decode, resize and display stages. Keep the capture API stable if a faster transport becomes necessary.

## Capture from Python

```python
from tinysr.camera.capture import CameraStream
from tinysr.camera.photos import upscale_photo

port = "CAMERA_PORT"
with CameraStream(port) as camera:
    frame = camera.read()
    frame.save("work/camera_photos/sample.jpg")

result = upscale_photo(frame.image(), roi=(110, 50, 140, 140), device="auto")
result.save("work/camera_photos/sample_4x.png")
```

Use one `CameraStream` in one thread for each connected camera. `read()` returns a JPEG-backed `Frame` with a session-local number and host arrival time. It raises on timeout or transport failure. The context releases the serial port on exit. `python -m tinysr camera capture` uses this same API for single shots. Call `upscale_photo(image)` for the bicubic control.
