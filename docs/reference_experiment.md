# Desktop reference experiment — v1

## Purpose and status

This experiment compares bicubic, the recovered C16 FP32 model, RealESRNet x4plus and Real-ESRGAN x4plus on exactly the same frozen QVGA frames. It is a capability/quality screen without an embedded storage ceiling. No new training is involved. Camera feasibility and compression are later decisions after a useful quality result.

The code and software contracts have been checked using generated inputs and compact untrained witnesses. Actual official-checkpoint inference, CUDA behavior on an execution machine and real-camera quality are execution gates, not established results of the patch.

## Model implementation and provenance

The references use the upstream x4 RRDBNet layout: 64 feature channels, 23 residual-in-residual dense blocks, growth width 32, and 16,697,987 learned parameters. Each RRDB contains three five-convolution dense blocks. The long skip, 0.2 residual scaling, nearest-neighbor 2× stages and convolution reconstruction preserve the upstream operation and checkpoint names. Output is direct RGB, not a normalized residual to add to bicubic.

The inference-only architecture is adapted from [BasicSR RRDBNet](https://github.com/XPixelGroup/BasicSR/blob/master/basicsr/archs/rrdbnet_arch.py). Registry integration, training initialization helpers and x1/x2 input modes are omitted. The upstream Apache-2.0 license is included under `src/tinysr/models/licenses/`. This narrow adapter avoids importing the complete BasicSR/torchvision training stack.

Checkpoint URLs are the fixed official release assets selected by the [Real-ESRGAN inference script](https://github.com/xinntao/Real-ESRGAN/blob/master/inference_realesrgan.py): `RealESRNet_x4plus` from release v0.1.1 and `RealESRGAN_x4plus` from v0.1.0. The loader prefers `params_ema` when present, otherwise `params`, and uses strict state loading and `weights_only=True`.

Acquisition records the downloaded model identity locally and rejects subsequent changed cache contents. This provides repeat-run identity after official HTTPS acquisition; it is not a claim of an upstream signed checksum. A partial download is not published as a complete checkpoint. Model weights and receipts remain in ignored local storage.

## Comparison design

```mermaid
flowchart TD
    A["Frozen QVGA frame and ROI"] --> B["Bicubic full-frame control"]
    A --> C["C16 tiled residual inference"]
    A --> D["Whole-frame RRDBNet RGB inference"]
    B --> E["Same ROI and boundary fade"]
    C --> E
    D --> E
    E --> F["Local blind pairs and ratings"]
    F --> G["Image-free result package"]
```

References infer on the entire 320×240 frame and produce 1280×960 RGB. For the blinded comparison, their predicted face regions are blended into the same bicubic frame using the historical 16-output-pixel boundary fade. Thus candidate backgrounds remain identical. C16 retains its native 64/58 tile contract. Raw whole-frame reference PNGs are also saved locally for subsequent inspection; do not open labeled outputs before the initial blind review.

This is a system-level model comparison, not a controlled isolation of loss functions: the pretrained references have different training histories. Face enhancement/restoration plugins are disabled. There is no automatic tiling or CPU fallback. Whole-frame CUDA memory failures remain explicit failures; a later explicitly selected CPU or FP16 experiment must use a new results directory. FP32 is the default reference precision; C16 remains FP32 even if reference FP16 is explicitly requested.

## Run

Install PyTorch with the appropriate CPU or CUDA build, then install this checkout in editable mode. Python 3.12 and current PyTorch interfaces are the software-check baseline. Downloading or invoking this experiment does not require TensorFlow, OpenCV, BasicSR, torchvision or a camera connection. `weights_only=True` requires a compatible PyTorch release; use PyTorch 2.6 or newer.

```powershell
# verify real accelerator execution and save local diagnostics
.venv/Scripts/python.exe -m tinysr reference preflight --device cuda --output work/reference_preflight.json

# acquire both fixed official checkpoints into ignored storage
.venv/Scripts/python.exe -m tinysr reference fetch --cache work/reference_weights

# reuse an existing frozen scene manifest
.venv/Scripts/python.exe -m tinysr reference compare --scenes work/scenes_v1.json --cache work/reference_weights --device cuda --output work/reference_v1
```

Legacy frozen scene manifests remain accepted. Their absolute source paths and local image fingerprints remain local. Optional associated camera bicubic controls must belong to the same frozen source; absent controls use a labeled Pillow bicubic surrogate.

For an existing confirmed face photograph without a manifest:

```powershell
# replace the source path and coordinates with a locally confirmed scene
.venv/Scripts/python.exe -m tinysr reference scene --source SOURCE_IMAGE --roi 96 56 128 128 --face-confirmed --output work/scenes_v1.json
```

That command does not detect or confirm a face automatically. It records an explicit operator assertion. It rejects a non-QVGA source, an invalid ROI, changed controls or an already-existing output file. Existing scenes and outputs are never replaced by a new comparison run.

## Review and return results

Each scene produces six blind pair images under `work/reference_v1/local_only/<scene>/`. Review equal-size full-frame panels and 1:1 face crops. Complete `local_only/review.csv`: supply an anonymous rater ID, choose `A`, `B` or `tie`, and fill both artifact fields with `yes` or `no`. Missing ratings remain pending. Do not infer quality from numerical change counts or inference completion.

```powershell
# summarize ratings with separate wins, ties, losses and direct model comparisons
.venv/Scripts/python.exe -m tinysr review --results work/reference_v1

# refresh the image-free package after review
.venv/Scripts/python.exe -m tinysr reference export --results work/reference_v1
```

The run writes `metrics_only.zip` automatically, including when an inference stage fails. Export refreshes that derived package after review without rerunning models. The preflight also writes a small image-free ZIP beside its detailed local JSON. Failed inference retains an error receipt in `local_only/failure.json`; raw exception text, local paths and detailed machine identity are not exported.

Public packages allowlist model identities, parameter/file sizes, precision, timings, memory observations, stage status, scene count and pair-review aggregates. They contain no photographs, image fingerprints, full frozen manifests, keys, GPU names, host inventories, personal paths or raw error logs. Keep the complete `local_only/` directory on the execution machine.

## Timing and memory interpretation

Model loading/download and PNG encoding are outside the reported forward timing. C16 timing sums nine adapter calls where applicable; each includes tensor transfer and readback. Reference timing covers one whole-frame forward with synchronized CUDA input/output transfer. Composition is reported separately. Each is a single observed pass, not a warmed median/p95 benchmark. Peak CUDA allocation/reservation includes the resident model and is sampled per candidate; these figures are not camera memory or whole-system physical RAM. CPU peak memory is not estimated.

## Decision

Inspect hair, skin, eyes, geometry, ringing, waxy texture and invented detail at matched sizes. A worthwhile reference can motivate domain adaptation and controlled perceptual training. Marginal references motivate input/degradation and achievable-quality investigation. Neither outcome justifies assuming that compression is required or that a desktop model is camera-compatible.
