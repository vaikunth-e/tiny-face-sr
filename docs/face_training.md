# Desktop 8× face training on Unity

## What this update does

This update trains a deeper model on a GPU and returns weights for desktop photo processing. It uses 128×128 whole-face inputs and genuine 1024×1024 targets. Camera capture, face selection and aligned photo restoration remain desktop operations; this package does not deploy the detector or SR model onto the RT1062.

The first stage uses L1 reconstruction loss. Its purpose is to establish reconstruction before a separately evaluated perceptual fine-tuning stage. No perceptual or adversarial objective is silently included. A visually smooth L1 result is not proof that further texture improvement is impossible. Convergence under this loss is not convergence under every possible objective.

Preparation stages the 20,000 training and 100 validation originals from the existing larger membership manifest, excluding its 100 reserved test images. It copies each original once into an ignored portable data directory. Low-resolution inputs are generated during training, rather than storing many versions of every image. These are already aligned FFHQ originals; preparation does not run YuNet on the targets or assert exact agreement with its five-landmark camera framing.

Each Unity allocation continues the same persistent output directory. Checkpoints save the weights, optimizer, random state, shuffled sample order, update position and learning-rate decisions. A scheduler time limit pauses work; it does not declare convergence. Validation progress controls learning-rate reductions and the plateau stop. The 300-epoch limit is a separate administrative safeguard.

## Model

`models/face_sr.py` implements a residual CNN inspired by EDSR's structure. It is a new compact implementation, not an imported pretrained EDSR checkpoint. The input convolution makes 64 feature channels. Sixteen residual blocks each contain a 3×3 convolution, ReLU, another 3×3 convolution and an input skip; their learned branch is scaled by 0.1. A body-output convolution and another skip combine these features with the input features. Three learned ×2 stages each use a 3×3 convolution into 256 channels followed by PixelShuffle to return to 64 channels at double the width/height. A final RGB convolution predicts a correction added to Pillow's full 8× bicubic background.

This gives 38 convolutions and **1,665,283 parameters**. The final convolution begins at zero, so the initial output is exactly bicubic. Other layers begin with ordinary PyTorch initialization. The first update changes the output head; gradients reach the earlier features after it becomes nonzero. No batch-normalization, discriminator or teacher model is present. All layers are trainable. Width and block count are configuration fields; the delivered substantive configuration uses 64 and 16. Input geometry is fixed at 128→1024 for this workflow.

`ResidualBlock.forward` returns `x + 0.1*layers(x)`, preserving a direct gradient path. `FaceSR.forward(low,bicubic)` creates low-resolution features, applies the body and skip, enlarges them in three stages, checks correction/background shape equality and adds the correction. It does not clamp during optimization: gradients remain available outside the display range. Validation PSNR and saved previews clamp to [0,1].

## Prepare data on Windows

From the repository root in PowerShell, after applying and committing the patch:

```powershell
& {
    $source = Read-Host "Directory containing the original 1024x1024 FFHQ PNGs"
    .\.venv\Scripts\python.exe -m tinysr face-sr prepare `
        --source $source --output work/face_sr_data
    if ($LASTEXITCODE -ne 0) { throw "Data preparation stopped." }

    git archive --format=zip --output=work/tinysr_face_sr_source.zip HEAD
    if ($LASTEXITCODE -ne 0) { throw "Source archive failed." }

    $bytes = (Get-ChildItem work/face_sr_data -File -Recurse | Measure-Object Length -Sum).Sum
    "Prepared data size: {0:N2} GiB" -f ($bytes / 1GB)
}
```

`Read-Host` requires the original-image directory, not the older prepared 64×64 pairs. Preparation defaults to `data/manifests/ffhq_20000.json`; `--manifest` can explicitly choose another established membership file. Test rows are excluded. Every required original must be present. This can require tens of gigabytes of additional storage, depending on the original files' encoded sizes; the command reports actual staged bytes rather than assuming a size.

`git archive HEAD` exports committed tracked source, including normal bundled baselines, into the ignored ZIP. It does not include private context, untracked files or the staged dataset. Code must be committed before archive creation. Preparation can be repeated after an interruption: it verifies existing image receipts rather than duplicating successful copies. A conflicting existing output identity, changed image or missing receipt stops it. Do not delete old model results merely to make room without checking which checkpoints are still needed.

## Transfer and Unity setup

Use the verified SSH account/key and project storage. Define `$unity`, `$unitySsh` and `$faceRemote` in this PowerShell window. The first is the host/account, the second an array of SSH options, and the third an absolute remote directory chosen for this run. The chat handoff supplies concrete values for the current installation.

```powershell
& {
    ssh @unitySsh $unity "mkdir -p -- '$faceRemote'"
    if ($LASTEXITCODE -ne 0) { throw "Remote directory creation failed." }
    scp @unitySsh work/tinysr_face_sr_source.zip "${unity}:$faceRemote/"
    if ($LASTEXITCODE -ne 0) { throw "Source transfer failed." }
    scp @unitySsh -r work/face_sr_data "${unity}:$faceRemote/"
    if ($LASTEXITCODE -ne 0) { throw "Dataset transfer failed." }
    ssh @unitySsh $unity
}
```

This uploads the new larger prepared dataset, not camera photographs. `scp -r` transfers its directory recursively and prints file progress. It is not a byte-resuming transfer tool; repeating it can retransmit existing files. Complete the transfer before submitting training. An SSH failure after successful copies does not erase the remote files. Remote training needs its own copy of the code and images; it does not send individual GPU calculations back to a Windows process.

In the Unity Bash shell, set `face_remote` to the same absolute directory, then:

```bash
cd "$face_remote" || exit
unzip -q tinysr_face_sr_source.zip -d TinySR || exit
cd TinySR || exit
export TINYSR_PYTHON="$(realpath ../../tinysr-venv/bin/python)"
export TINYSR_DATA="$(realpath ../face_sr_data)"
export TINYSR_OUTPUT="$(realpath -m ../run)"
"$TINYSR_PYTHON" -c 'import torch, PIL, numpy; print("Torch:", torch.__version__)' || exit
submission=$(sbatch --parsable scripts/face_sr.slurm) || exit
job_id=${submission%%;*}
printf '%s\n' "$job_id" | tee job_id.txt
squeue -j "$job_id"
tail -n 30 -F "face-sr-${job_id}.log"
```

The source directory must be new for initial extraction. Do not extract changed source over an active run. The relative interpreter path reuses the existing Unity environment in the parent project directory; verify that path against the chat's concrete location. No pip installations occur in this block. The import check runs on the login node without training or requiring a GPU; the actual model runs in the allocated Slurm job.

The exports supply absolute environment paths to the submitted script. `sbatch --parsable` returns the scheduler job ID; removing text after `;` handles an optional cluster suffix. `tee` stores the ID for later log access. `squeue` reports waiting/running state. `tail -F` follows the log even if it has not yet appeared. Ctrl+C stops following, not the job.

The script requests one GPU in `gpu-highvram`, four CPU cores, 24 GB host RAM and four hours. Slurm assigns the GPU; no particular card is guaranteed. Host RAM is not GPU VRAM. `PYTHONPATH` points at this source directory, so no second source installer is needed. `OMP_NUM_THREADS=4` bounds CPU math threads. The script launches Python unbuffered, requests up to 300 additional epochs in that allocation, and waits for the owned child. A two-minute pre-timeout USR1 warning is forwarded to Python, which stops and preserves its most recent complete checkpoint. An interruption can repeat at most the updates since that checkpoint; it does not preserve a half-finished optimizer step.

## Resume and inspect

After leaving the log:

```bash
sacct -j "$job_id" --format=JobID,State,Elapsed,MaxRSS,ExitCode
```

Inspect the log's final message and `metrics_only.zip` status, not just Slurm's state. A paused Python process may exit normally even though model training is unfinished. Unexpected exceptions should be diagnosed before another submission. When the log reports a job boundary or pause, submit the **same script with the same three exported variables**:

```bash
submission=$(sbatch --parsable scripts/face_sr.slurm) || exit
job_id=${submission%%;*}
printf '%s\n' "$job_id" | tee job_id.txt
squeue -j "$job_id"
tail -n 30 -F "face-sr-${job_id}.log"
```

This reuses `run/last.pt`. Do not change the output directory to continue training. A floor plateau or maximum-epoch stop is terminal under the saved configuration and will not silently start another training phase. If a hard kill leaves `run.training.lock`, confirm in Slurm that no writer remains before removing only that lock. A lock error is not a reason to delete the run. After logging in again, re-export the same paths before submission.

For a deliberately bounded first test, the CLI also accepts `--epochs-per-job 1`. It finishes the current epoch and exits at that administrative boundary. It does not change the saved configuration or establish convergence. On a normal desktop, an example is `python -m tinysr face-sr run --data work/face_sr_data --output work/face_sr_run --device cuda --epochs-per-job 1`; use the repository venv interpreter and run from the repository root. `--device cpu` is explicit CPU opt-in, intended for functional checks rather than substantive training.

## Return results to Windows

Type `exit` to leave Unity and return to PowerShell. After the job has finished or paused, use:

```powershell
& {
    New-Item -ItemType Directory -Force work/face_sr_returns | Out-Null
    scp @unitySsh "${unity}:$faceRemote/run/best.pt" work/face_sr_returns/best.pt
    if ($LASTEXITCODE -ne 0) { throw "Checkpoint download failed." }
    scp @unitySsh "${unity}:$faceRemote/run/metrics_only.zip" work/face_sr_returns/metrics_only.zip
    if ($LASTEXITCODE -ne 0) { throw "Metrics download failed." }
    scp @unitySsh -r "${unity}:$faceRemote/run/local_only/review" work/face_sr_returns/
    if ($LASTEXITCODE -ne 0) { throw "Validation preview download failed." }
    explorer.exe (Resolve-Path work/face_sr_returns/review).Path
}
```

The directory creation is idempotent; subsequent downloads replace files with the same names. Download only after the writer stops so model and metric snapshots are consistent. `best.pt` is the lowest degraded-validation L1 model; `last.pt` on Unity contains the full continuation state. If no full training epoch has completed, `best.pt` and the initial sheets are still the epoch-zero bicubic baseline; `last.pt` may already contain many updates. Resume until the first full validation before judging the learned result. The review sheets show **bicubic, current model, HR**, left to right, from the latest completed epoch, which can differ from the epoch of `best.pt`. Share the image-free metrics ZIP for numerical analysis. The review PNGs and checkpoints remain local/ignored. No optimizer state is needed for desktop inference.

For a saved camera photo, choose a new review output path:

```powershell
& {
    $photo = Read-Host "Path to an original 320x240 camera photo"
    .\.venv\Scripts\python.exe -m tinysr face-sr review `
        --photo $photo --checkpoint work/face_sr_returns/best.pt `
        --output work/face_sr_camera_review --device auto
    if ($LASTEXITCODE -ne 0) { throw "Camera review failed." }
    explorer.exe (Resolve-Path work/face_sr_camera_review).Path
}
```

This uses the installed YuNet model, chooses a sole face automatically, or asks for explicit `--face 1`, `--face 2`, etc. if several are detected. The output must not already exist. It saves the 128×128 input, bicubic 2560×1920 background and reconstructed 8× image locally. It does not yet add this checkpoint as a selectable model in the GUI. The detector, crop preparation and reverse-placement API are shared with that application; a CLI review avoids changing its working C16 controls during training development.

## Detailed implementation

### `prepare`

The function validates manifest membership using the existing shared validator, removes test rows, and binds preparation to the manifest hash and 1024 target size. It indexes numeric PNG stems under the supplied source, rejecting duplicate image IDs. Each required image must be exactly 1024×1024 and decode successfully. The source is hashed, copied through a temporary file and published to `train/` or `val/`; a receipt binds original and copied bytes. Existing files require matching receipts and current hashes. The portable `pairs.json` records only relative paths, split IDs and digests. It is written after all rows succeed, so partial preparation is not treated as a complete dataset. A crash between image publication and receipt writing can leave an unreceipted file that requires inspection before retry.

### `FacePairs.sample`

This opens one 1024 target, optionally flips both target and derived observation horizontally, and uses a local NumPy generator seeded by the caller. A degraded example blurs the HR image with a radius of 0–0.7 input pixels expressed at the 8× HR scale, reduces with bicubic to 128, adds Gaussian noise with standard deviation 0–0.015 on [0,1], and JPEG-encodes at quality 70–100 before decoding RGB. A clean example uses only bicubic reduction. These ranges are explicit starting assumptions, not a measured RT1062 image-formation model. The intact HR image remains the target. The low image is enlarged with Pillow bicubic to supply the additive background. All three images become float CHW tensors divided by 255.

Training selects three quarters degraded and one quarter clean examples using the step/sample position, and uses distinct reproducible seeds on each update. Validation uses fixed seeds and separately evaluates fully clean and fully degraded sets. No stochastic global NumPy state needs restoring. HR targets are never synthesized by enlarging small originals. Training data are aligned FFHQ, but detector framing errors, diverse poses and unseen camera degradations remain possible sources of mismatch.

### `validate` and `save_review`

Validation switches to eval/inference mode and measures every validation image twice. Unclipped RGB L1 is the optimization metric. Clipped RGB PSNR is a diagnostic, averaged per image, with MSE floored at 1e-12 for finite JSON. This differs from older luma PSNR numbers and should not be compared as if identical. Nonfinite aggregate scores raise. Progress prints every 25 examples. No reserved test rows are loaded.

`save_review` reuses the first three fixed degraded validation inputs and writes complete bicubic/model/HR sheets. It overwrites only the latest named previews under `local_only/review`, limiting image accumulation. It does not retain every epoch image or contain camera photos. `best.pt`, `last.pt` and scalar history preserve model selection and continuation; richer historical visual retention can be added deliberately if needed.

### `run`, `_run`, and checkpoint closure

`run` exclusively creates a sibling training lock before touching run state. Normal completion and errors remove it in `finally`; a hard termination may not. It temporarily installs a USR1 handler and restores the previous handler. A deliberate interruption pauses without serializing possibly half-updated in-memory state. The last fully published checkpoint is the recovery boundary.

`_run` loads configuration, checks fixed input geometry and positive budgets/patience, validates all portable paths and current image hashes, rejects duplicate IDs/test rows, and constructs train/val datasets. Data verification prints every 100 entries and repeats on startup for integrity; it can take appreciable storage-read time. It seeds Torch, disables CUDA TF32 and nondeterministic algorithm selection, builds FaceSR and Adam, and reuses `BatchOrder` from the existing trainer. No edits to the existing engine or remote identity workflow are needed. One epoch is the integer number of complete batches; a remainder smaller than a batch is dropped by the shared sampler at reshuffle, not padded with repeated examples.

The resume identity binds config, pair-manifest hash, Torch version, selected device string and hashes of the new trainer/model plus shared engine. It permits relocation of the portable bundle; it refuses code, configuration, runtime or pixel changes. It does not claim bitwise equivalence across different GPU architectures or kernels. The same saved RNG and sample cursor reproduce uninterrupted training under matching execution conditions; this was tested on CPU.

On a new run it publishes an initial checkpoint before validation. Initial validation establishes best and scheduler anchor, saves a bicubic-initialized `best.pt`, and updates `last.pt`. Each update selects indices from the saved sampler, derives deterministic degraded tensors, computes L1 without clipping, checks finite loss, backpropagates and steps Adam. It reports every 25 updates and saves every 250. The checkpoint atomically serializes model/Adam/sampler/Torch CPU and CUDA RNG/state to `last.pt` using the existing `atomic_save` utility. A serialization failure does not intentionally replace the previous checkpoint but can leave a temporary file.

At an epoch boundary, validation runs first. Any lower degraded L1 saves a new `best.pt`. A relative improvement of at least 0.1% over the scheduler anchor resets patience. Three epochs without that meaningful improvement halve the learning rate, down to 1e-6. At the floor, six further nonimproving checks stop with `plateau`. Tiny improvements can update best without resetting patience. The initial rate is 1e-4. Reaching 300 epochs records `maximum_epochs`, distinct from plateau. This is a practical validation-plateau rule, not a proof of global optimum or visual adequacy.

After each epoch it saves state, scalar history and the latest review. A job's epoch allowance is not included in the immutable config, so a one-epoch test can continue under a longer allocation without changing the experiment. An interruption repeats work since the last checkpoint; it never saves a partly completed update as resumable. Only one GPU is used. There is no distributed training, automatic job resubmission, mixed-precision training, VGG or GAN in this first stage.

### `export_metrics`

The function constructs one JSON document from internally generated scalar histories, fixed stage/status and the explicit no-camera-HR flag. It writes a temporary ZIP and replaces `metrics_only.zip`. It does not glob the output directory. Model weights, training image hashes, usernames, absolute paths, host inventories and image files are absent. A failed update leaves the prior checkpoint and metrics; interrupt handling can export a more recent in-memory scalar history without making that a newer optimizer checkpoint.

### `review` and generalized `compose_aligned`

Review loads an original QVGA photo locally, runs the shared detector, requires a sole face or an explicit numbered choice, and builds the same five-landmark crop. It loads `best.pt` strictly into the configured network. The predictor builds a 128 input and matching 1024 Pillow bicubic background, runs the model and subtracts that same background to return only normalized correction. `compose_aligned` now accepts explicit `size` and `scale`; defaults retain the older 64/4 C16 behavior. Its matrix, pixel-center offset, output extent and projected canvas follow the supplied 128/8 geometry. It fades and inverse-maps only residual×255 onto the original frame's bicubic 8× background. Thus zero residual preserves the background exactly. The output remains in the selected photo's coordinates; it is not a pasted face of arbitrary size.

### CLI and scheduler script

The new `face-sr` subcommands dispatch to the same maintained module. Configuration and data paths are explicit, and all work uses the unified `python -m tinysr` CLI. The Slurm script supplies resource requests and forwards an administrative stop; its Bash guards reject missing environment variables. It neither creates a venv nor starts work on a login node. All substantive Python source runs from the archived checkout. Existing identity-training functions and configs are not modified by this delivery.

## Evidence and limitations

A reduced-width actual optimizer test ran two epochs continuously and as two one-epoch jobs; it asserted identical model tensors and complete scalar state, and exercised config-change rejection and lock cleanup. The complete repository suite passed 89 checks with two optional skips. A separate full 64-channel/16-block model completed a real 128→1024 CPU forward/backward/Adam update with finite gradients. Preparation tests checked exclusion of test IDs, repeat preparation and rejection of changed data. Eight-times composition was tested with zero correction for exact bicubic retention. Existing C16 defaults remain covered. These are software witnesses, not substantive face training or Unity GPU benchmarks.

The first Unity job remains necessary to measure throughput, GPU memory and host compatibility. Training quality and convergence are pending. No claim is made that 20,000 faces, this architecture or L1 alone suffice for near-reference photographic detail. Perceptual continuation will be designed from the reconstruction result and kept as a separate comparable stage. Original inputs, targets and camera tests remain available for judging faithful detail rather than contrast alone.

## Coverage

| Source | Explained sections |
|---|---|
| `models/face_sr.py`: block/model constructors and forwards | Model |
| `training/face_sr.py`: preparation, dataset sampling | Detailed preparation/data |
| Validation and review-sheet generation | Validation/review |
| Training lock, signals, optimizer, sampler, resume and plateau | Run/checkpoint |
| Image-free export and local camera review | Export/review |
| `camera/alignment.py`: explicit sampling/output geometry | Generalized composition |
| `cli.py`, JSON config and Slurm wrapper | Commands and scheduler |
| Regression and full-size execution witnesses | Evidence |
