# TinyFaceSR

TinyFaceSR captures photographs with the OpenMV Cam RT1062 and uses neural networks to enlarge faces. The desktop viewer provides live video, photo browsing, face selection, model selection and result comparison.

The camera runs two INT8 models: a compact 4× CNN and an 8× generative model that enlarges a 128×128 crop to 1024×1024. The 8× model extracts features once and enlarges them in tiles, allowing the camera to complete inference within its memory limits. The computer controls the camera and displays its results. Desktop mode also supports automatic face detection and larger 3×/8× models.

## Results

The project compares INT8 super-resolution with bicubic interpolation and checks tiled inference against the whole-model output. See [quantized faces](docs/quantized_faces.md) and [split inference](docs/split_inference.md) for the evaluation procedures. Generated detail is not necessarily present in the original scene.

The models use [Flickr-Faces-HQ (FFHQ)](https://github.com/NVlabs/ffhq-dataset), introduced by Karras, Laine and Aila in [A Style-Based Generator Architecture for Generative Adversarial Networks](https://arxiv.org/abs/1812.04948). The dataset is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); individual photographs retain their own licenses.

## Install

From the repository root, use Python 3.10 or newer with Tkinter installed.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -e ".[camera,faces,metrics,test]"
```

Install [PyTorch](https://pytorch.org/get-started/locally/) with CUDA for GPU processing or CPU support otherwise. On Linux, use `.venv/bin/python` in place of `.venv/Scripts/python.exe`.

## Open the camera viewer

Install the [camera application](docs/camera_service.md) and [8× model](docs/tiled_viewer.md). Close OpenMV IDE and run:

```powershell
.venv/Scripts/python.exe -m tinysr camera view
```

The viewer connects automatically to a single recognized camera. Otherwise, select its port and click **Connect**. Use **Take photo** or **Open photo**, draw a rectangle around a face, select C16 4× or Small GAN 8×, and click **Upscale face**. **Original** and **Result** switch views. C16 saves the enlarged full photograph on the camera; the GAN saves the enlarged face on the computer after camera inference.

## Use desktop processing

```powershell
.venv/Scripts/python.exe -m tinysr camera fetch-detector
.venv/Scripts/python.exe -m tinysr camera view --backend desktop
```

Connect the camera or open a local JPEG/PNG. Use **Detect faces** or draw a rectangle. **Aligned C16 4×** enlarges the photograph around the selected face. **Face crop** displays the model input. **Save result** exports the result.

Select a 3× or 8× checkpoint from `models/library/`. **Enlarge original crop** produces the full enlarged face. **Reduce and restore crop** reduces the crop first, then reconstructs it at the original size for comparison. Desktop photographs and results remain under `work/`.

## Development and technical reference

```powershell
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m tinysr models audit
.venv/Scripts/python.exe -m tinysr --help
```

[Operations](docs/operations.md) covers training, evaluation and deployment. [Model interfaces](docs/model_interface.md) describes the networks and their inputs and outputs. Source is in `src/tinysr/`, tests in `tests/`, and generated files in ignored `work/` and `results/` directories.
