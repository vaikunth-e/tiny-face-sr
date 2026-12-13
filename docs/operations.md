# Operations

Run commands from the repository root in the installed Python environment. Use `--help` for additional arguments. See the [README](../README.md) for normal viewer operation.

## Camera and model checks

```sh
python -m tinysr camera view --benchmark work/preview_fps.json
python -m tinysr models audit
python -m tinysr models verify --output work/baseline_verification.json
python -m pytest -q
```

Keep Live visible for the 60-second preview benchmark. `models verify` compares C16 PyTorch, FP32 and INT8 exports on synthetic images using PyTorch and LiteRT or TensorFlow. Linux runtime dependencies are in `requirements/litert-linux.txt`.

The C16 converter requires the `convert` extra and calibration tiles shaped `[N,64,64,3]` with normalized RGB. Larger generators use [deployment conversion](deployment.md).

```sh
python -m tinysr models convert --checkpoint MODEL.pt --calibration TILES.npy --output work/conversion
python -m tinysr camera resources --port CAMERA_PORT --output work/resources
python -m tinysr camera run --port CAMERA_PORT --output work/device_check --mode auto
```

The standalone `camera run` uses `/tinysr_rt1062/c16/residual_int8.tflite` or `--model-path`; use `--mode manual --manual X Y WIDTH HEIGHT` or `--mode bicubic`. It uses the camera's FOMO center detector rather than desktop YuNet. For resident deployment see [camera application](camera_service.md), [split inference](split_inference.md), [ROM](rom_models.md) and [tiled viewer](tiled_viewer.md). [Job checks](camera_job_check.md) and [standalone demo](tiled_demo.md) verify full execution.

## Train

Prepare original FFHQ images once. The command copies selected training and validation PNGs and excludes the reserved test split. The older `data prepare` command creates fixed baseline pairs instead.

```sh
python -m tinysr face-sr prepare --source ORIGINAL_PNG_DIRECTORY --output PREPARED_DATA_DIRECTORY
```

For a new Slurm campaign, install the project and CUDA PyTorch on the cluster and set:

```bash
export TINYSR_PYTHON=/path/to/environment/bin/python
export TINYSR_DATA=/path/to/prepared_data
export TINYSR_ORIGINAL=/path/to/original_8x_checkpoint.pt
export TINYSR_CAMPAIGN=/path/to/new_campaign
export TINYSR_PARTITION=gpu-highvram
bash scripts/campaign_start.sh
```

Optional allocation variables are `TINYSR_CONSTRAINT` and `TINYSR_ACCOUNT`. The launcher audits data, prepares VGG/LPIPS assets and submits CUDA preflight, five reconstruction preparations and fourteen objective candidates. Each training allocation requests one GPU, four CPUs, 48 GiB RAM and five days. Jobs checkpoint before the time limit.

```bash
squeue -u "$USER" -o '%.18i %.26j %.10T %.12M %.12l %R'
"$TINYSR_PYTHON" -m tinysr campaign status --plan "$TINYSR_CAMPAIGN/plan.json" --root "$TINYSR_CAMPAIGN/runs"
"$TINYSR_PYTHON" -m tinysr campaign collect --root "$TINYSR_CAMPAIGN/runs" --output "$TINYSR_CAMPAIGN/metrics_only.zip"
```

Keep active jobs on their original source and environment. For continuation, use a new checkout, the original `TINYSR_DATA` and `TINYSR_SOURCE_CAMPAIGN`, a new `TINYSR_CAMPAIGN`, and `bash scripts/campaign_continue.sh dense_3_gan dense_8_gan`. This imports saved training state for selected objectives; subsequent resume checks require exact source fingerprints. Open-ended runs continue validation without an automatic GAN convergence declaration.

```sh
python -m tinysr campaign control --root NEW_CAMPAIGN/runs --node dense_8_gan --action stop
python -m tinysr campaign capture --plan ORIGINAL_CAMPAIGN/plan.json --root ORIGINAL_CAMPAIGN/runs --output work/comparison_400k --step 400000 --nodes small_8_pixel small_8_perceptual small_8_gan
```

Stop saves full state. Clear the request with `--action resume` after the job leaves the queue, then requeue its original Slurm ID. Capture requires matched saved snapshots and validation results, and exports numeric histories and image comparisons to a new folder. See [identity training](identity_training.md) and [quantization quality study](quality_study.md) for separate experiments. Identity training uses `TINYSR_SOURCE_CAMPAIGN`, `TINYSR_CAMPAIGN`, `TINYSR_DATA`, `TINYSR_PYTHON` and `bash scripts/campaign_identity_start.sh`.

## Review models

```sh
python -m tinysr face-sr reconstruct --photos PHOTO.png --checkpoint MODEL.pt --roi 20 20 128 128 --reduction 3 --output work/reconstruction_check --device auto
python -m tinysr campaign review --photos PHOTO.png --checkpoint MODEL.pt --roi 20 20 128 128 --output work/full_output_check --device auto
python -m tinysr face-sr offline --data PREPARED_DATA_DIRECTORY --checkpoint ORIGINAL_8X.pt --output work/offline_check --device auto
```

ROI is `(x,y,width,height)`; without it, reconstruction requires exactly one detected face. Reconstruction compares at original crop size; full-output review retains native model scale. Offline review uses synthetic camera frames and genuine HR controls. Place desktop `.pt` checkpoints in `models/library/` and restart the viewer to list them. Desktop crop enlargement accepts crops up to 512 pixels wide.

## Compare external models

```sh
python -m tinysr quality fetch
python -m tinysr quality scene --source PHOTO.png --roi 110 50 140 140 --face-confirmed --output work/scene.json
python -m tinysr quality init --scenes work/scene.json --output work/quality_check
python -m tinysr quality run --results work/quality_check --models RealESRGAN_x4plus --device auto
python -m tinysr quality setup --kind codeformer --torch-index https://download.pytorch.org/whl/cu126
python -m tinysr quality run --results work/quality_check --models CodeFormer_w05 CodeFormer_w09 --external-config work/quality_external.json --device cuda
python -m tinysr quality review --results work/quality_check --available
python -m tinysr quality export --results work/quality_check
```

CodeFormer requires its separate Python 3.10–3.12 environment, Git and CUDA. Use a compatible PyTorch wheel index. The review freezes candidates and uses identical scenes, crops and backgrounds. Complete `local_only/review.csv` using anonymous rater IDs, A/B/tie preferences and yes/no artifact ratings; rerun review before export. `quality control` creates known-reference scenes. The separate `compare` command checks C16 against bicubic.

## Deployment research

[Deployment costs](deployment.md) covers conversion and C16 timing. [Quantized faces](quantized_faces.md) compares whole-face outputs; [execution speed](execution_speed.md) covers alternate schedules. Keep private photos and raw console files in ignored storage. Share image-free metrics by default.
