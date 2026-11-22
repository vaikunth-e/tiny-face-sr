# Desktop quality ceiling screen

Establish useful image quality before imposing embedded storage, operator or latency limits. This screen compares complete pretrained pipelines. It does not isolate architecture or loss effects, and a good large model does not guarantee an equally good deployable student.

## Candidates

| Output ID | Purpose |
|---|---|
| RealESRGAN_x4plus | Existing GAN reference, reused when source, ROI and background match |
| HAT_L_SRx4_ImageNet | Full HAT-L reconstruction reference |
| Real_HAT_GAN_SRx4 | Standard real-world HAT GAN |
| Real_HAT_GAN_SRx4_sharper | Sharper HAT GAN; official file is named `Real_HAT_GAN_sharper.pth` |
| CodeFormer_w05 | Face restoration at fidelity weight 0.5 |
| CodeFormer_w09 | Same face pipeline at fidelity weight 0.9 |
| SUPIR_v0Q | Diffusion restoration, fixed seed 1234 and 50 sampling steps |

Bicubic is the common control. HAT uses the optional Spandrel implementation with strict architecture/scale checks and tensor-only checkpoint loading. HAT and RRDB infer complete QVGA frames in FP32 without tiling. CodeFormer adds desktop detection, alignment, restoration and inverse warping. Its adapter retains the original QVGA coordinates instead of accepting the helper's automatic small-frame enlargement. A missing center face, a face outside the confirmed ROI, a failed forward pass, or wrong output geometry is a failure rather than a substituted bicubic result.

SUPIR uses the original SDXL base and Q restoration weights. Captioning is disabled. Its positive prompt is `a natural photograph`, negative prompt is `painting, illustration, deformed`, guidance is 4, restoration control is 1 and color fixing is Wavelet. Diffusion weights use FP16 with FP32 autoencoder computation. This is one reproducible configuration, not an exhaustive search for the best possible image. No seed search, automatic tiling, smaller model or silent CPU fallback follows a failure. A memory failure does not count as poor image quality.

All final candidates use the identical face ROI, 16-output-pixel boundary fade and bicubic background. Raw predictions are also retained locally. Source images, commands, logs, dependency inventories, manifests, receipts and blind keys stay under ignored `work/`.

```mermaid
flowchart TD
    A["Frozen sources and ROIs"] --> B["Sequential desktop inference"]
    W["Ignored weights and isolated dependencies"] --> B
    B --> C["Shared ROI composition"]
    C --> D["Blind visual review"]
    H["Separate synthetic HR references"] --> E["Reconstruction scores"]
    C --> E
    D --> F["Image-free metrics ZIP"]
    E --> F
```

## 1. Install and initialize

Run from the TinySR root in an existing CUDA-enabled environment:

```powershell
.venv/Scripts/python.exe -m pip install -e ".[quality,metrics,test]"
.venv/Scripts/python.exe -m tinysr quality fetch
.venv/Scripts/python.exe -m tinysr quality init --scenes work/reference_v1/local_only/frozen_scenes.json --reuse-reference work/reference_v1 --output work/quality_v1
```

Fetch downloads only the three selected HAT files from fixed IDs verified against the authors' model folder. Downloads receive local SHA256 receipts; changed cached identities are rejected. These are acquisition records, not upstream signed checksums. Retrying preserves completed downloads.

Reuse checks every original source fingerprint, ROI and saved bicubic background. It copies the raw RealESRGAN prediction and applies composition once. For additional scenes, freeze a new CSV/manifest as described in README section 3 and initialize a separate screen without `--reuse-reference`; the old one-scene run cannot supply predictions for additional inputs. Prefer several varied development scenes and reserve a separate collection for later confirmation.

## 2. Run HAT

```powershell
.venv/Scripts/python.exe -m tinysr quality run --results work/quality_v1 --models HAT_L_SRx4_ImageNet Real_HAT_GAN_SRx4 Real_HAT_GAN_SRx4_sharper
```

Repeating a run command retries failures and skips completed candidates. Failed attempts have separate directories under `local_only/attempts/<model>/attempt_*`; inspect `failure.json` and any `console.txt` there. Nonzero exit means at least one requested model failed. `metrics_only.zip` refreshes after each candidate. A `screen.lock` rejects simultaneous inference/review writes; verify an interrupted process has stopped before removing a stale lock.

Single-pass timings are diagnostic. HAT/RRDB include forward execution and tensor transfer. CodeFormer also includes detection, alignment and inverse warping. SUPIR includes sampling, transfer and color fixing. External process time additionally includes interpreter startup, loading and file handling. These are not comparable latency rankings or repeated-run benchmarks.

## 3. Set up and run external models

These commands create separate ignored environments and fixed upstream source checkouts. They are dependencies of the maintained TinySR tree; they do not replace the main environment. Git, network access and substantial disk space are required. SUPIR checkpoints and dependencies occupy many gigabytes. Standard CLIP-L assets can be cached on first use. The OpenCLIP bigG text weights are initialized from the verified local SDXL base as described below. Processing remains local.

```powershell
.venv/Scripts/python.exe -m tinysr quality setup --kind codeformer
.venv/Scripts/python.exe -m tinysr quality run --results work/quality_v1 --models CodeFormer_w05 CodeFormer_w09 --external-config work/quality_external.json
.venv/Scripts/python.exe -m tinysr quality setup --kind supir
.venv/Scripts/python.exe -m tinysr quality run --results work/quality_v1 --models SUPIR_v0Q --external-config work/quality_external.json
```

External sources include the checkpoint mirror described below. Fixed external profiles require Python 3.10–3.12 and pair Torch 2.6 with torchvision 0.21, using CUDA 12.6 wheels by default. `setup --torch-index` selects a compatible alternative index. Exact revisions, checkpoint/auxiliary hashes, packages, requests and commands are recorded locally. Setup checks upstream inference component imports before downloading checkpoints. It emits `work/quality_runtime/<family>/setup_metrics.zip` even on failure, with private details in `setup_failure_local.json` and `import_console_local.txt`. Installer/import compatibility, official pretrained execution and GPU memory fit must be validated on the execution machine. Setup success alone is not inference success.

### Recovering interrupted SUPIR acquisition

When the external environment is already installed, continue with:

```powershell
.venv/Scripts/python.exe -m tinysr quality setup --kind supir --weights-only
.venv/Scripts/python.exe -m tinysr quality run --results work/quality_v1 --models SUPIR_v0Q --external-config work/quality_external.json
```

Version 1.2.1 acquires `SUPIR-v0Q.ckpt` from a pinned **community mirror**, not the failing Google Drive transfer. Its SHA256 is published by the mirror; it is not an author-signed checksum. The fixed SDXL publisher revision has a separate pinned size and SHA256. Source URLs and verified identities are retained in local receipts. Existing valid weights are hashed and reused; conflicting complete files are preserved and rejected.

Transfers use 16 MiB HTTP byte ranges and verify the exact `206` status, start/end/total and response length. Transient transport errors receive bounded retries. Fully received ranges are flushed to `<filename>.partial`; the adjacent identity JSON binds the partial to the fixed URL, size and digest. Rerunning the same command resumes there. A matching whole-file SHA256 and byte count are required before publishing the final checkpoint. Incorrect range responses, conflicting partial identities and checksum mismatches fail explicitly. Legacy unidentified `.part` files are not appended to or removed. Verify any downloading process has stopped before removing a stale `.download.lock`.

Checkpoint sources and published identities:

- SUPIR-Q mirror: https://huggingface.co/camenduru/SUPIR/blob/97b24ec4d42bbdf6b3c5a8d701f78ac67aacba04/SUPIR-v0Q.ckpt
- SDXL publisher: https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/462165984030d82259a11f4367a4eed129e94a7b/sd_xl_base_1.0_0.9vae.safetensors

### Local OpenCLIP text initialization

Version 1.2.2 addresses a separate construction-time download in OpenCLIP. The upstream text embedder builds a full image/text model and immediately deletes its visual branch. The required text tensors already exist under `conditioner.embedders.1.model.*` in the pinned SDXL base.

The worker temporarily wraps only the expected `ViT-bigG-14` / `laion2b_s39b_b160k` factory call. It constructs that architecture with external pretraining disabled, loads **all nonvisual state** from the local base checkpoint and verifies keys and shapes. Only missing `visual.*` state is allowed. The upstream embedder then discards the unused visual branch, and its normal SDXL-then-SUPIR loading sequence proceeds. Incomplete text coverage fails before inference; there is no accepted randomly initialized text fallback. The wrapper is restored even after exceptions.

The parent validates the pinned SUPIR and SDXL file hashes before starting the worker. Results identify `text_encoder_initialization=sdxl_base` and report the loaded tensor count. This is initialization from the existing checkpoint, not a smaller text model or an altered quality setting. Source-header inspection finds 390 matching text tensors. Actual GPU execution still requires validation.

After applying this update, retry the failed candidate directly:

```powershell
.venv/Scripts/python.exe -m tinysr quality run --results work/quality_v1 --models SUPIR_v0Q --external-config work/quality_external.json
```

The installed runtime and verified primary checkpoints are reused. Existing external cache files are preserved. No standalone application, replacement source checkout or additional contribution policy is introduced.

## 4. Review fine features separately

After the intended candidates complete:

```powershell
.venv/Scripts/python.exe -m tinysr quality review --results work/quality_v1
```

Seven models plus bicubic produce 28 pairs per scene. Inspect anonymous `pair_*.png` sheets before labeled outputs. Use `source_qvga.png` and `source_nearest.png` as the original face reference. Keep pair IDs and fill `local_only/review.csv` with anonymous rater IDs:

| Column | Values and assessment |
|---|---|
| preference | A / B / tie: overall appearance |
| fine_detail_preference | A / B / tie: useful eye, hair, beard or skin features, beyond increased contrast |
| source_consistency_preference | A / B / tie: preservation of discernible facial structure and resemblance |
| objectionable_artifact_A/B | yes / no: artificial features, halos, smearing or changed geometry |

Leave uncertain/unreviewed decisions blank; they remain pending. A tie is an assessed tie. Source consistency does not prove true recovery of missing camera detail. If failures prevent the full screen, `quality review --available` explicitly freezes only completed candidates and retains missing/failed statuses. Starting review freezes the candidate set; changing candidates requires a new screen and never overwrites existing ratings.

After editing the CSV:

```powershell
.venv/Scripts/python.exe -m tinysr quality export --results work/quality_v1
```

Export recomputes all criteria. Completion requires every criterion and artifact flags. Each criterion reports wins/ties/losses and scene-weighted rates. Send only `work/quality_v1/metrics_only.zip`; it excludes photographs, source fingerprints, free-form errors, local paths and environment inventories.

## 5. Known-reference controls

Replace `FFHQ_ROOT` with an authorized local source collection:

```powershell
.venv/Scripts/python.exe -m tinysr quality control --source FFHQ_ROOT --count 8 --output work/quality_control_v1
.venv/Scripts/python.exe -m tinysr quality run --results work/quality_control_v1/screen --external-config work/quality_external.json
.venv/Scripts/python.exe -m tinysr quality review --results work/quality_control_v1/screen
.venv/Scripts/python.exe -m tinysr quality export --results work/quality_control_v1/screen
```

Only existing validation membership is used; the reserved TinySR test set stays untouched. Original source images must be at least 560 pixels per side; prepared 256×256 training targets are rejected as substitutes. Each 560×560 HR face is reduced bicubically to 140×140 and embedded in a constant QVGA canvas. Use `reference_hr.png` for consistency review. PSNR/SSIM use gamma-coded BT.601 luma over the face interior, excluding the boundary fade. Exports label these scores `synthetic_validation` and keep `camera_hr_ground_truth=false`.

This fixed canvas/degradation is a controlled fidelity diagnostic, not a validated camera simulator. Upstream pretrained models may have seen these public images; upstream-disjointness is not asserted. Scores do not establish real-camera accuracy, identity recognition performance or a universal ranking.

## Sources and terms

- HAT and official model folder: https://github.com/XPixelGroup/HAT
- Spandrel descriptor and architecture implementation: https://github.com/chaiNNer-org/spandrel
- CodeFormer and fidelity control: https://github.com/sczhou/CodeFormer
- SUPIR and sampling controls: https://github.com/Fanghua-Yu/SUPIR

External code and weights retain upstream terms and are acquired locally, not redistributed here. CodeFormer uses the NTU S-Lab license; SUPIR specifies non-commercial use. Desktop quality references are not promised embedded deployment artifacts.
