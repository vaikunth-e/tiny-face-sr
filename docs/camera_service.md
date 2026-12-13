# Camera-owned application

The resident OpenMV application provides live preview, capture, file browsing and C16 inference. The same viewer runs the [tiled 8× GAN](tiled_viewer.md) on the camera.

## Install

```powershell
.venv/Scripts/python.exe -m tinysr camera prepare-app --output work/camera_app
```

Use a new output directory. With the camera off, copy the generated `main.py` and `TinyFaceSR/` to an SD card root. Back up existing files first. Insert the card and power-cycle the camera. An SD card provides room for the 320×240 RGB565 BMP originals and 1280×960 C16 results (about 2.35 MiB each). The generated tree includes `app/`, `models/c16-4x.tflite`, `photos/`, `results/` and `config.json`. Install the split GAN components separately using [split inference](split_inference.md) and [ROM storage](rom_models.md).

Close OpenMV IDE, then run `python -m tinysr camera view`. The viewer connects to one recognized camera automatically; select a port otherwise. It communicates with the installed app rather than replacing the boot script.

## Use

**Live** displays QVGA JPEGs. **Take photo** saves a new BMP; **Open photo** browses camera originals and results. Draw a face rectangle, select C16 and click **Upscale face**. C16 corrects the selected region and uses bicubic enlargement elsewhere. Selections requiring more than 16 tiles are rejected. Preview pauses during inference. Manual selection is used in camera mode; automatic detection is available in desktop mode.

For a 60-second preview measurement, run `python -m tinysr camera view --backend camera --benchmark work/camera_service_fps.json` and remain in Live. `displayed_fps` measures the viewer, not inference. Reports use new filenames on repeat runs.

## Autonomous capture

Set `capture_interval_ms` in `config.json` to `5000` for periodic capture, or `0` to disable it. Set `auto_upscale` to `true` with a fixed `[x,y,width,height]` ROI for C16 processing. Capture and processing run sequentially. Storage is not automatically cleared. Completed files are published by rename; partial files are hidden.

## Protocol

`camera/service.py` implements `CameraClient`; `device/openmv/service.py` handles commands, and `service_boot.py` adapts sensor and image operations. `camera/service_viewer.py` owns the interface and serial worker. Requests are JSON lines; replies contain a `TSR1` header, sequence ID, size, SHA-256 digest and binary payload. The host rejects corrupt replies and closes the connection. The service uses USB serial at 115200 with binary standard streams and `select.poll()`; debug traffic uses a separate protocol. Do not edit the mounted drive while the app writes files.
