# Fixed-student quality comparison

This study fine-tunes the accepted `small_8_gan/best_lpips.pt`: residual C64/B16, nominal input 128×128, native output 1024×1024, 1,665,283 parameters. It preserves the architecture and the original checkpoint. Smaller memory use remains a separate execution problem.

| Arm | Additional supervision | Quantization |
| --- | --- | --- |
| ordinary | ground truth, VGG features, adversarial feedback | post-training INT8 |
| qat | same feedback | simulated quantization during fine-tuning, then INT8 export |
| distill | same feedback plus teacher-output L1 | post-training INT8 |
| distill_qat | same feedback plus teacher-output L1 | simulated quantization during fine-tuning, then INT8 export |

All arms start from identical copied student bytes. They use the same seed, shuffled pairs, effective batch two, microbatch one, Adam learning rate 0.00001 and fresh identically initialized discriminator. The accepted EMA inference checkpoint does not contain its original discriminator or optimizer state, so this study restarts those identically in all arms. Raw fine-tuned weights are evaluated in all arms; averaging weights separately could invalidate saved QAT ranges.

Training has no default update or epoch endpoint. Validation runs every 1,000 updates. An eligible checkpoint must keep L1 within 5% of the frozen student's L1 in both input modes. The controller watches mean LPIPS across those modes; lower means perceptually closer. After at least 5,000 updates, four validations without a 0.2% relative improvement halve both learning rates. Once the rate reaches 0.00000125, eight more validations without that improvement stop the arm. These are explicit experiment settings, not a universal rule for GAN convergence. They can establish a validation plateau, not prove global convergence. The best eligible checkpoint is retained even if later training worsens it. No result replaces the accepted model automatically.

All arms apply the same stopping rule, but may finish at different updates. Every 5,000 updates they also save a complete inference snapshot. `python -m tinysr.training.quality_study common --study STUDY` records the largest update shared by all four completed or paused arms. Exporting that same `--step` in every arm isolates the treatment from extra training time. Comparing each arm's `best.pt` is a separate comparison of its best validation result. The untouched accepted INT8 model remains the fifth reference in both comparisons.

Each GPU job requests five days and checkpoints/requeues at the allocation warning. That is a scheduler limit per allocation, not a training endpoint or a runtime promise. An optional `--updates` cap is available for explicit smoke checks only.
Ground-truth L1 and VGG feedback have weights 1, adversarial feedback ramps to 0.1 over 500 updates, and teacher-output L1 has weight 0.2. Teacher feedback supplements the existing objectives. Feature-level distillation and architecture pruning are not implemented here.

## Teacher selection

CPU preparation copies the accepted student and any available `large_8_gan`, `large_8_perceptual` and `dense_8_gan` best-LPIPS checkpoints from the original campaign. It also checks the separate `generative_dense_v2` continuation for a same-task dense 8× teacher. Explicit `--candidates` paths can replace that list. It reuses its audited original-image data and verified VGG/LPIPS assets. No dataset is downloaded or duplicated.

A GPU screen evaluates the frozen student and candidates on the complete validation split, for both direct and two-step 8× observations. A candidate must have lower LPIPS in both modes and no more than 5% L1 regression in either mode. The lowest aggregate LPIPS among eligible candidates wins. Larger parameter count alone never qualifies a teacher. A 3× checkpoint is rejected. If none qualifies, ordinary and QAT can run, while the two distillation arms refuse to train. Inspect the screen's first-three-face panels before interpreting metric selection as a visual improvement.

Screening and training use the established validation split for selection. The reserved test split is rejected; this package does not consume it or claim test performance. Existing checkpoint-selection uncertainty remains.

## QAT and exports

The maintained residual correction topology is shared by the PyTorch simulation and TensorFlow export. Weights use symmetric per-output-channel 8-bit grids with 254 intervals. Activations use affine per-tensor 8-bit grids with 255 intervals. The graph includes residual multiplications/additions and PixelShuffle ordering. Bicubic addition remains outside the integer correction core, as in the existing deployment.

Ranges are initialized with up to 32 deterministic training examples, updated during the first 1,000 fine-tuning updates, then frozen. Clipping and rounding have straight-through training gradients. Export retains the trained fake-quant boundaries and checks the actual input/output quantization ranges. Bias accumulation, integer requantization and kernel implementation can still differ from the simulation. Training-to-TensorFlow parity and actual exported integer error are separate checks.

Prepare and convert each completed or paused arm using separate PyTorch and TensorFlow interpreters if needed:

```bash
python -m tinysr.conversion.quality_export prepare --study STUDY --arm qat --output BRIDGE
python -m tinysr.conversion.quality_export convert --bridge BRIDGE --output EXPORT
```

The conversion environment needs TensorFlow CPU and this checkout's existing conversion dependencies. It does not need PyTorch for `convert`. `prepare` reads only training examples for calibration and disjoint validation examples for numerical witnesses. The default 16-pixel graph is an export benchmark; stitching those tiles would alter the whole-face function. `prepare` exports `best.pt` by default. Use the identical `--step NUMBER` from `comparison.json` in each arm for the equal-update comparison. An arm with no eligible checkpoint has no `best.pt`; it must not be silently promoted.

After all four exports exist, evaluate complete validation faces with actual integer kernels:

```bash
python -m tinysr.evaluation.quality_integer --study STUDY --output INTEGER_REVIEW \
  --models accepted=ACCEPTED_INT8 ordinary=ORDINARY_INT8 qat=QAT_INT8 \
           distill=DISTILL_INT8 distill_qat=DISTILL_QAT_INT8
```

Use the previously accepted INT8 file for `accepted`, preserving its exact bytes. The evaluator resizes graphs in memory to the nominal whole-face input; it does not stitch small tiles. It saves full-image L1, PSNR and LPIPS for both observation modes, and the first three full-resolution examples. It resumes completed image/model pairs from its private identity receipt. `--count 2` is an optional smoke check; the report distinguishes it from full validation. The interpreter and metric dependencies must coexist for this final evaluation. Real camera photographs still need a visual comparison through the existing review tools. No export is installed on the camera automatically.

## Priority and recovery

Deploy this committed source to a new frozen checkout. Never replace the source of queued or running jobs. Set `TINYSR_PYTHON`, `TINYSR_WORKSPACE`, `TINYSR_SOURCE_CAMPAIGN`, `TINYSR_QUALITY_STUDY` and `TINYSR_PAUSE_RECEIPT`; then run `bash scripts/quality_launch.sh` from that checkout. The existing optional partition, account and GPU constraint variables are supported.

The launcher inventories the current user's `sr-` jobs, excluding the new `sr-q-` study. It retains scheduler metadata and submitted batch scripts in a private receipt. Before changing scheduling, it checks every running trainer's source fingerprint, existing resume state and submitted wrapper. Unrecognized running preparation, preflight or dispatcher jobs cause a refusal; let those short jobs finish before retrying. AFE jobs are outside this scope.

It puts user holds on old running and pending jobs, verifies priority zero, then sends the submitted wrapper's trapped USR1 warning. The original trainer finishes its current update, atomically saves its full state, exits with its existing pause code and requeues into the hold. No forced cancellation, suspended allocation or source modification is used. The CPU preparation allocation requires a newer checkpoint and held pending scheduler state before launching GPUs. A timeout leaves the holds in place for inspection. New unrecorded jobs also block launch. Do not submit other TinySR campaigns during the priority window; the helper cannot prevent later manual submissions.

```bash
python -m tinysr.training.priority_jobs status --receipt PAUSE_RECEIPT
```

If preparation succeeds, `STUDY/launch.json` records the teacher screen and four arm jobs. Ordinary and QAT can start independently; distillation jobs wait for the screen. Read current progress with `python -m tinysr.training.quality_study status --study STUDY`. Numeric per-arm results are under `STUDY/runs/ARM/metrics_only.zip`, with progress and full resume checkpoints beside them. Each allocation has an advance-warning checkpoint path. An explicit `stop.request` in an arm's run folder pauses it without automatic requeue; clear the marker before requeuing that job. Preserve the new checkout after launch because its exact bytes are part of resume identity.

After this comparison, resume the older jobs with:

```bash
python -m tinysr.training.priority_jobs release --receipt PAUSE_RECEIPT
```

Only holds created by this receipt are released. Original Slurm IDs, dependencies, source, environment and output locations remain in use. Existing holds remain held. Do not resubmit the original campaigns from scratch. Holding these jobs changes ordering within this workload; it does not override other users' scheduler priority.

## Validation boundary

Executed local checks cover exact CPU pause/resume for all four arms, fake-quant gradients and unchanged float topology, small 3×/8× TensorFlow transfer and strict INT8 conversion, trained boundary-range retention, reserved-test rejection, mocked hold/signal/release ordering and unrelated-job exclusion. Small nonzero networks establish software behavior, not full-model quality, CUDA runtime or physical camera feasibility. Unity scheduling and the full trained-model comparison remain pending deployment.

Primary references: [Slurm holds and requeue](https://slurm.schedmd.com/scontrol.html), [Slurm batch signaling](https://slurm.schedmd.com/scancel.html), [TensorFlow fake quantization](https://www.tensorflow.org/api_docs/python/tf/quantization/fake_quant_with_min_max_vars_per_channel).
