# Operations

Run commands from the repository root. Examples below use `python` from an activated project environment; PowerShell users can substitute `.venv/Scripts/python.exe`, and Linux users `.venv/bin/python`. Every command group exposes its arguments through `--help`.

## Viewer and camera API

The **SR model** drop-down lists `.pt` files already present in tracked `models/library/`. Give selected checkpoints descriptive filenames, commit them with the code, and restart the viewer after adding files. The viewer reads that folder and does not copy or rename models.

The viewer uses the most recent complete frame, rather than queuing stale previews. Its FPS display counts frames presented by the desktop application. To save a 60-second measurement, run:

```sh
python -m tinysr camera view --benchmark work/preview_fps.json
```

Keep **Live** visible for the measurement. Switching away or reconnecting restarts it. The target is more than 20 displayed frames per second; actual throughput depends on capture, USB transfer and desktop display. This command measures preview, not neural inference speed.

Capture and C16 processing are also available without the GUI:

```python
from tinysr.camera.capture import CameraStream
from tinysr.camera.photos import upscale_photo

with CameraStream("CAMERA_PORT") as camera:
    frame = camera.read()
    frame.save("work/camera_photos/sample.jpg")

result = upscale_photo(frame.image(), roi=(110, 50, 140, 140), device="auto")
result.save("work/camera_photos/sample_4x.png")
```

Replace `CAMERA_PORT` with the operating system's serial port name. One thread must own each camera connection. `Frame.save()` preserves the received JPEG bytes. `upscale_photo(image)` without an ROI returns bicubic 4×; with an ROI it applies native C16 tiles there. `upscale_aligned_photo(image, crop)` instead resamples one selected face square to C16's 64×64 input. Both return a Pillow image.

**Enlarge original crop** accepts crops up to 512 pixels wide and feeds the original crop directly to the selected 3× or 8× model. A 128-pixel crop becomes 384 or 1024 pixels wide, respectively. The model PNG retains every output pixel; the comparison sheet is a smaller preview. Ordinary enlargement uses bicubic interpolation and supplies the baseline. For this direct enlargement, the first and third panels contain the same ordinary enlargement. There is no separately captured high-resolution reference. Files stay under ignored `work/campaign_reviews/`.

**Reduce and restore crop** uses the selected reduction factor to shrink the original crop, then runs the model and resamples its result to the original crop dimensions. For example, a 128-pixel crop reduced 2× becomes a 64-pixel input; an 8× model produces 512 pixels, which are then downsampled to 128 for comparison against the original crop. This test asks how well the model restores deliberately removed information. Files stay under ignored `work/reconstruction/`. The reduction control has no effect on **Enlarge original crop**.

The batch campaign review command retains its existing native and reduced-input review files. Opening a model from the library does not train it or modify its checkpoint.

## Prepare original images once

Use an output directory on a drive with enough space for the selected originals. This command **copies** the selected training and validation PNGs; it does not download them, remove the source, or create a link to it. Rerunning verifies and reuses already completed copies. The reserved test split is excluded.

```sh
python -m tinysr face-sr prepare --source ORIGINAL_PNG_DIRECTORY --output PREPARED_DATA_DIRECTORY
```

The result is a portable bundle of original 1024×1024 PNGs, receipts and `pairs.json`. All campaign candidates share it. `data audit` and `data prepare` are separate commands for the older fixed 64→256 baseline-pair format retained with the identity work; do not substitute that format for campaign originals.

## Train CNN candidates

`campaign` uses one training implementation for residual and residual-dense CNNs, 3×/8× enlargement, and pixel/perceptual/adversarial objectives. Model shapes and losses are described in [Model interfaces](model_interface.md). The original 64-channel, 16-block 8× checkpoint supplies the matching small model's initial weights. Other architectures receive their own reconstruction preparation before objective comparisons.

On a Slurm cluster, install the project and a compatible CUDA PyTorch build in a Linux environment. Place the source, prepared images and initial checkpoint on cluster storage before submitting. This is ordinary remote training: data and code are read on the cluster, not streamed from a desktop during each update. For a **new** campaign, set these variables in Bash, replacing each placeholder with its real path:

```bash
export TINYSR_PYTHON=/path/to/environment/bin/python
export TINYSR_DATA=/path/to/prepared_data
export TINYSR_ORIGINAL=/path/to/original_8x_checkpoint.pt
export TINYSR_CAMPAIGN=/path/to/new_campaign
export TINYSR_PARTITION=gpu-highvram
# optionally set TINYSR_CONSTRAINT and TINYSR_ACCOUNT for the allocation
bash scripts/campaign_start.sh
```

The launcher verifies the original checkpoint, creates the plan, and submits a CPU preparation job, a CUDA preflight and a dispatcher. Preparation downloads VGG19 and LPIPS evaluation assets into the campaign directory and audits the existing images. The dispatcher submits one GPU job per training node: five shared reconstruction preparations and fourteen objective candidates. Dependencies wait for the required preparation, while independent nodes can run in parallel. Each training job requests one GPU, four CPUs, 48 GiB host RAM and up to five days. Cluster policy and availability determine whether and when that request can run.

Training saves periodic checkpoints and handles Slurm's advance warning before the time limit. A saved pause requests requeue; actual requeue permission is cluster-dependent. Inspect `launch.txt`, `jobs.json`, scheduler state and the job log before retrying a failed or duplicate submission.

```bash
squeue -u "$USER" -o '%.18i %.26j %.10T %.12M %.12l %R'
"$TINYSR_PYTHON" -m tinysr campaign status --plan "$TINYSR_CAMPAIGN/plan.json" --root "$TINYSR_CAMPAIGN/runs"
"$TINYSR_PYTHON" -m tinysr campaign collect --root "$TINYSR_CAMPAIGN/runs" --output "$TINYSR_CAMPAIGN/metrics_only.zip"
```

Use `campaign submit --help` for direct submission, dry runs and continuation through `--until-epoch`. Preparations use validation-driven learning-rate reduction and stopping. Objective candidates use a substantial fixed update schedule, not a claim that GAN quality has converged. Select checkpoints using held-out metrics, saved validation images and artifact inspection; discriminator loss alone is not a stopping criterion.

**Keep existing training jobs on their original source and environment.** Resume checks include code fingerprints. This refactor can load existing inference checkpoints, but it is not a migration of active optimizer states to changed source. Do not unpack a source update over a directory used by queued or running jobs.

## Review saved models

For identity-aware fine-tuning, see [Identity-aware GAN training](identity_training.md).
`scripts/campaign_identity_start.sh` uses the existing `TINYSR_SOURCE_CAMPAIGN`,
`TINYSR_CAMPAIGN`, `TINYSR_DATA` and `TINYSR_PYTHON` variables. It prepares shared
assets, runs a CUDA preflight for all twelve comparisons, then submits independent
open-ended GPU jobs. Keep its source and environment separate from active runs.

For a controlled reconstruction at the original crop dimensions:

```sh
python -m tinysr face-sr reconstruct --photos PHOTO.png --checkpoint MODEL.pt --roi 20 20 128 128 --reduction 3 --output work/reconstruction_check --device auto
```

`--roi` is `(x, y, width, height)` in source pixels. Without it, the command requires exactly one detected face. Reconstruction saves the reduced input, bicubic control, model result, original reference and sheet; model output is resized to the original reference dimensions when necessary. `metrics_only.zip` reports the checkpoint's actual 3× or 8× scale.

For full enlarged output, use:

```sh
python -m tinysr campaign review --photos PHOTO.png --checkpoint MODEL.pt --roi 20 20 128 128 --output work/full_output_check --device auto
python -m tinysr face-sr offline --data PREPARED_DATA_DIRECTORY --checkpoint ORIGINAL_8X.pt --output work/offline_check --device auto
```

The offline check places validation-image observations in synthetic camera frames to compare crop geometry with genuine HR controls. It is an 8× evaluation, not a camera capture or a test of 3× candidates.

## Compare external references

`quality` is the single workflow for CodeFormer and Real-ESRGAN. It uses frozen 320×240 scenes, identical face regions and a shared bicubic background. Fetch Real-ESRGAN, initialize a scene and run the chosen candidates:

```sh
python -m tinysr quality fetch
python -m tinysr quality scene --source PHOTO.png --roi 110 50 140 140 --face-confirmed --output work/scene.json
python -m tinysr quality init --scenes work/scene.json --output work/quality_check
python -m tinysr quality run --results work/quality_check --models RealESRGAN_x4plus --device auto
```

CodeFormer uses a separate environment and a fixed upstream checkout. Setup installs its dependencies and downloads restoration, detection and parsing weights. Python 3.10–3.12 and Git are required for that profile. Its inference worker requires CUDA. The following setup uses a CUDA wheel index; replace it if the runtime requires another compatible index:

```sh
python -m tinysr quality setup --kind codeformer --torch-index https://download.pytorch.org/whl/cu126
python -m tinysr quality run --results work/quality_check --models CodeFormer_w05 CodeFormer_w09 --external-config work/quality_external.json --device cuda
```

After all desired candidates have run, use `python -m tinysr quality review --results work/quality_check --available`. This freezes the candidate set; unfinished candidates require a new screen for later comparisons. Open `local_only/review.csv` and the numbered `pair_*.png` sheets. For each row, enter a consistent anonymous `rater_id`; enter `A`, `B` or `tie` separately for overall preference, fine detail and source consistency; enter `yes`/`no` for each objectionable-artifact column. Rerun review to summarize ratings, then `quality export --results ...` to refresh the image-free archive. `quality control` creates validation-only known-reference scenes. The separate `compare` command retains C16 versus bicubic comparisons for embedded regression work.

## Verify and run on the camera

```sh
python -m tinysr models audit
python -m tinysr models verify --output work/baseline_verification.json
python -m pytest -q
```

`models verify` needs PyTorch and a compatible TFLite runtime. Linux can install `requirements/litert-linux.txt`; TensorFlow is the fallback where LiteRT is unavailable. The check compares the retained C16 checkpoint with its float and INT8 exports on synthetic images. It does not establish camera quality or device latency.

`models convert` supports the four-convolution residual baseline topology, not the larger campaign CNNs. Install the `convert` extra for TensorFlow. INT8 conversion requires representative normalized RGB tiles in a NumPy array shaped `[N,64,64,3]`.

```sh
python -m tinysr models convert --checkpoint MODEL.pt --calibration TILES.npy --output work/conversion
python -m tinysr camera resources --port CAMERA_PORT --output work/resources
python -m tinysr camera run --port CAMERA_PORT --output work/device_check --mode auto
```

Place the verified C16 INT8 file at `/tinysr_rt1062/c16/residual_int8.tflite` on the camera, or supply `--model-path`. `camera run` sends a temporary MicroPython program; detection, interpolation, C16 inference and final JPEG creation run on the camera. Use `--mode manual --manual X Y WIDTH HEIGHT` to bypass its center-based detector, or `--mode bicubic` for interpolation alone. Desktop YuNet face detection and the camera's FOMO center detector are separate implementations.

## Continue a campaign until review supports stopping

Deploy updated source into a separate cluster checkout. `scripts/campaign_continue.sh` reads the original campaign through `TINYSR_SOURCE_CAMPAIGN`, uses the same `TINYSR_DATA`, and writes to a new `TINYSR_CAMPAIGN`. Pass the chosen objective identifiers as arguments. It queues a CUDA preflight and a dispatcher, then one GPU job per selected identifier. Each allocation requests five days and resumes after a checkpointed wall-time pause.

```bash
export TINYSR_SOURCE_CAMPAIGN=/path/to/original_campaign
export TINYSR_CAMPAIGN=/path/to/dense_continuation
bash scripts/campaign_continue.sh dense_3_gan dense_8_gan
```

A selected objective with no previous training starts from its completed reconstruction parent. A completed objective imports its full training state into the new output directory. Import checks configuration, data, assets, runtime and generator code, records the former trainer fingerprints, and permits the reviewed trainer update. Subsequent resumes require exact fingerprints again. The original campaign must finish writing a selected checkpoint before import. Its saved outputs remain the comparison baseline.

`--open-ended` removes the objective epoch endpoint. The existing learning-rate milestones still apply, reaching 0.00000625 after update 300000 under the default configuration. Validation remains once per epoch. The code does not automatically stop on a GAN plateau or change its losses. `progress.json` shows current phase, recent session throughput, time to the next validation, learning rate, and validation trends. It updates every 25 training updates and every 25 validation examples. No estimate of eventual completion is possible for an open-ended run.

The trend report compares the best result in the latest five validations with the best before that window. Relative improvement below 0.1% raises a review indicator independently for each metric. The indicator is guidance for inspecting the fixed review images, not an automatic convergence declaration. Session throughput includes validation and checkpoint time since startup; inherited `training_seconds` records update work only. Scheduler state remains authoritative after abrupt process or node failure.

```bash
python -m tinysr campaign status --plan ORIGINAL_CAMPAIGN/plan.json --root NEW_CAMPAIGN/runs
python -m tinysr campaign control --root NEW_CAMPAIGN/runs --node dense_8_gan --action stop
```

A stop request is checked between complete updates and validation images. The trainer saves the complete checkpoint, reports `stopped_by_request`, and exits successfully without requeueing. Clear the request with `--action resume`, wait for the stopped job to leave the queue, then run `scontrol requeue JOB_ID` to resume its allocation. Requeue permission depends on the cluster. Never use the resume action on a process that is still stopping.

For a matched comparison, `campaign capture` requires every named objective's validation and snapshot at the specified update. It freezes numeric histories through that update into `metrics_only.zip` and available FFHQ panels from the initial, midpoint and matched epochs into `review.zip`. It adds contact sheets showing all selected models on the same three validation faces. Original sheets preserve full resolution. Contact sheets use tiles up to 384 pixels for navigation. These three faces support visual inspection; quantitative validation uses the full validation set. The capture performs no new inference and adds no model weights to the ZIPs. A local receipt records checkpoint paths and hashes outside both ZIPs.

```bash
python -m tinysr campaign capture --plan ORIGINAL_CAMPAIGN/plan.json --root ORIGINAL_CAMPAIGN/runs --output work/comparison_400k --step 400000 --nodes small_8_pixel small_8_perceptual small_8_gan
```

Capture requires a new output path and publishes the folder only after the complete export succeeds. `campaign collect` remains available for numeric reports from the newest saved states, including later open-ended training.
