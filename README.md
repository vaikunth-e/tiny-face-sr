# TinySR

TinySR captures OpenMV video and photographs, finds faces, and enlarges selected photo regions. It includes a small 4× CNN for camera integration and desktop 3×/8× CNNs for reconstruction and generative training. The larger desktop models are research candidates; they have not been deployed on the camera.

## Install

Run these commands from the repository root with Python 3.10 or newer. The viewer also needs Tkinter, which comes with the standard Windows Python installer and may require a separate system package on Linux.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -e ".[camera,faces,metrics,test]"
```

Install PyTorch in that environment using the appropriate command from [the PyTorch installer](https://pytorch.org/get-started/locally/). Choose a CUDA build for GPU inference or training, or CPU for desktop use without a supported GPU. On Linux, replace `.venv/Scripts/python.exe` with `.venv/bin/python`.

## Open the camera viewer

Install the [camera-owned application](docs/camera_service.md) on the board first. Close OpenMV IDE so the viewer can own the USB connection, then run:

```powershell
.venv/Scripts/python.exe -m tinysr camera view
```

Camera mode is the default and connects automatically when exactly one OpenMV camera is recognized. Otherwise select its port and click **Connect**. **Take photo** saves and opens a photograph on the board. **Open photo** browses its Photos and Results folders; double-click a filename to display it. Draw a face rectangle on an original, choose the installed model, and click **Upscale face**. The board stores the result, which appears automatically; **Original** and **Result** switch between the two views. The larger desktop `.pt` models are available in desktop mode only.

## Use desktop processing

For local photo storage, automatic face detection and desktop models, run:

```powershell
.venv/Scripts/python.exe -m tinysr camera fetch-detector
.venv/Scripts/python.exe -m tinysr camera view --backend desktop
```

Click **Connect**. With one recognized OpenMV port, the viewer selects it automatically. Otherwise choose the port from the drop-down; it also accepts a manually typed port name. Click **Take photo** to save the displayed camera JPEG under ignored `work/camera_photos/`. **Open photo** opens a JPEG or PNG; **Live** returns to video.

For a face crop, click **Detect faces**, select a face if several are found, then use **Aligned C16 4×**. **Face crop** shows the actual 64×64 input sent to C16. You can draw a rectangle instead of using detection. **Original**, **Result** and **Save result** let you inspect and save the enlargement. C16 works on 320×240 photos and keeps a bicubic background outside the selected face region.

Place trained desktop 3×/8× `.pt` files in `models/library/` and commit them so other checkouts receive the same models. The viewer lists those filenames in **SR model** at startup; choose one and click **Enlarge original crop**. This feeds the original crop directly to the model and saves its full enlarged output. **Reduce and restore crop** deliberately reduces the crop first, runs the model, and resamples its output back to the original crop dimensions for comparison. The reduction control applies only to this restoration test. Both actions run on the computer and preserve the original photo.

## Development and technical reference

```powershell
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m tinysr models audit
.venv/Scripts/python.exe -m tinysr --help
```

[Operations](docs/operations.md) covers data preparation, training, evaluation and camera execution. [Model interfaces](docs/model_interface.md) defines the architectures, pixel units, crop geometry and measurement limits. Source lives in `src/tinysr/`; behavioral checks live in `tests/`. `work/` and `results/` are ignored locations for generated outputs, photos, datasets and checkpoints.
