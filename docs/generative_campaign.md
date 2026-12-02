# Generative face super-resolution campaign

## Scope

One maintained training implementation covers residual and residual-dense generators, scale three and eight, and pixel/perceptual/adversarial objectives. It creates fourteen final candidates and five shared reconstruction preparations. A completed legacy 64-channel, 16-block 8× checkpoint initializes the small 8× objectives immediately and the feature body of the small 3× preparation. Larger and dense models require their own reconstruction preparations. They are not silently initialized from incompatible weights.

| Family | Channels | Blocks | Parameters at 3× | Parameters at 8× | Final objectives |
|---|---:|---:|---:|---:|---|
| Residual small | 64 | 16 | 1,554,499 | 1,665,283 | pixel, perceptual, GAN |
| Residual large | 128 | 32 | 10,928,259 | 11,371,011 | pixel, perceptual, GAN |
| Residual dense | 64 | 23 | 16,919,555 | 17,030,339 | GAN |

A residual block has two 3×3 convolutions and a scaled skip. Each dense block has five 3×3 convolutions with concatenated features and growth 32; three dense blocks form one residual-in-residual block. The dense architecture is inspired by ESRGAN, but is not an exact reproduction: it uses the maintained bicubic-plus-correction interface and PixelShuffle enlargement. Three-times output uses one 3× shuffle; eight-times uses three 2× shuffles. Existing default 8× checkpoints retain identical parameter names and shapes.

## Training questions and observations

Three-times pairs use 128-square observations and 384-square targets made from the original FFHQ images. Eight-times pairs use 128-square observations and original 1024-square targets. All objectives for a given family and scale share the same prepared starting checkpoint and seed. Larger architecture comparisons include their different initialization and training histories; they are not isolated capacity proofs.

Training uses only the existing train split. Validation uses only its existing 100 validation members. The reserved neural test split is rejected by the CPU audit. Training observations deliberately use bicubic reduction without extra blur, noise or JPEG. The 8× family mixes direct 1024→128 reduction and two-stage 1024→256→128 reduction equally in expectation. This tests native-input enlargement and a captured-image proxy reduced twice before 8× enlargement. Camera realism beyond these controlled conditions remains a separate question.

## Objectives

- `pixel`: RGB L1 with weight 1
- `perceptual`: RGB L1 plus VGG feature distance with weight 1
- `gan`: those two terms plus conditional hinge adversarial feedback with weight 0.1

The frozen official VGG19 compares pre-activation conv2_2 and conv5_4 features. Feedback averages a resized global view (at most 256 square) and a native-resolution patch (at most 256 square). The discriminator sees generated/real patches concatenated with the same bicubic condition. It uses spectral normalization, four strided convolutions, leaky ReLU, and a logit head. It is training-only. The generator is the deployed candidate; neither VGG nor discriminator is needed for inference.

The adversarial weight ramps during the first five objective epochs. Generator and discriminator use Adam with beta values 0.9 and 0.99. Generator gradients are clipped to norm 1; discriminator gradients to norm 10. Initial objective learning rate is 0.0001, halved at updates 50,000, 100,000, 200,000 and 300,000. Generator evaluation uses an exponential moving average (EMA) with decay 0.999: each update keeps 99.9% of the averaged weights and adds 0.1% of the current weights. Both raw and EMA weights are saved for exact continuation; inference checkpoints contain EMA weights. Microbatch one with accumulation two gives effective batch two, preserving the previous dataset exposure convention while limiting peak memory. Four stateless data workers prefetch samples.

Reconstruction preparations begin at learning rate 0.0001 and halve after five validation epochs without a relative 0.1% L1 improvement, down to 0.000001. They may stop at the floor after the same patience, but never before ten epochs. There is no default epoch ceiling for these preparations; they continue until that validation rule is met. A deliberately supplied ceiling in a custom plan is labeled `warm_ceiling`, not convergence. Their best L1 weights become immutable `ready.pt` files shared by objective branches.

Objective schedules use an initial 400,000-update recipe, following the substantial update schedules used by BasicSR SRGAN and Real-ESRGAN. At 20,000 training images and batch two, this is 40 epochs, not a short preview. All objective branches get the same number of updates for a matched comparison. If membership does not divide this schedule exactly, the implementation completes the final epoch rather than silently changing epoch sampling. The terminal state is `schedule_complete`, not a claim of convergence. Runs can continue from both optimizer states, EMA, discriminator and sample position without resetting learning rates. A scheduler wall-time pause is not completion.

There is no universal scalar GAN convergence test in these recipes. Neither flat PSNR nor a discriminator loss near a particular number establishes that perceptual quality has stopped improving. This implementation therefore does not early-stop GANs on those quantities. Selection uses fixed validation outputs, separate pixel and perceptual measurements, artifact inspection and repeated finalist seeds. A continuation request should be based on that evidence; reaching 400,000 updates alone does not prove that additional training is useless.

## Established practice and deliberate adaptations

The implementation takes reconstruction pretraining, an explicit adversarial phase, substantial update schedules, Adam beta values, EMA, periodic checkpoints and held-out evaluation from established super-resolution practice. Its 400,000-update schedule and four learning-rate milestones follow the [BasicSR modified SRGAN recipe](https://github.com/XPixelGroup/BasicSR/blob/master/options/train/SRResNet_SRGAN/train_MSRGAN_x4.yml). Its pixel/perceptual/adversarial coefficients 1/1/0.1 take their starting scale from the [Real-ESRGAN recipe](https://github.com/xinntao/Real-ESRGAN/blob/master/options/train_realesrgan_x4plus.yml). They are starting settings, not transferable guarantees: the conditional hinge discriminator and global-plus-patch feature calculation differ from those projects. First-batch gradient norms are recorded for each weighted loss so ineffective or dominating feedback can be diagnosed.

The residual dense family follows ESRGAN's 23 residual-in-residual dense blocks, growth 32 and residual scaling, while retaining the project's correction-output interface. It is an ESRGAN-inspired architecture, not a pretrained official ESRGAN model or a claim of current best published quality. The effective batch is two full-face outputs rather than the larger batches of smaller random crops used by those recipes. Matching update counts therefore does not match their total image exposure. No numerical threshold proves equivalent training across these settings.

[AlexNet LPIPS 0.1](https://github.com/richzhang/PerceptualSimilarity) is used only for evaluation, separately from VGG training feedback. The Torch-native adapter uses official ImageNet AlexNet weights and the authors' calibrated linear weights. It implements their normalization and distance formula without importing Torchvision's unrelated operators. Full-resolution RGB inputs are compared; lower is closer to the reference. This is a perceptual similarity score, not proof that generated detail is true. FID is not used to stop these runs: a small, repeatedly inspected face-validation set is not a sufficient basis for a reliable distribution-level stopping claim.

## Outputs and evaluation

Each run contains `last.pt` (full resume state), `latest.pt`, `best_l1.pt`, `best_feature.pt`, `best_lpips.pt`, and inference snapshots per validation epoch. L1 and VGG-best checkpoints are named separately; neither automatically establishes the best-looking generative result. Inspect a fixed validation gallery and matched camera inputs before selecting. Numerical texture-feature improvements can coexist with changed facial details or artifacts.

Validation reports direct and two-stage observations separately for 8×. It includes model L1, RGB PSNR, VGG feature distance and independent full-resolution LPIPS, plus input-bicubic L1 and the stronger intermediate-original-bicubic L1 control. A local three-panel gallery shows bicubic/model/HR for three fixed validation members. Inspect exact saved epoch snapshots; do not silently substitute latest weights during a comparison. Record the chosen checkpoint before using any reserved test data.

`metrics_only.zip` contains an explicit numeric/configuration allowlist. Local reports, audit receipts, source paths, image-derived hashes, images and machine diagnostics remain private. `campaign collect` combines only those numeric reports from named submitted nodes.

## Full-output camera review

The existing viewer gains **Full output review**. Open a photograph, select a face or manual square, choose the returned generator checkpoint using **SR checkpoint** (the chooser accepts both 3× and 8× models), then click **Full output review**. It uses the checkpoint's saved scale, not the reduction dropdown. A 3× checkpoint saves direct threefold recovery against original crop pixels. An 8× checkpoint saves both native input enlarged eightfold and input reduced twofold then enlarged eightfold, without shrinking model output back to the original size. Separate full PNGs and compact labeled overviews are saved under ignored `work/campaign_reviews`.

For a 128-square source crop, native 8× output is 1024 square; half-input 8× output is 512 square. For 3× recovery, the crop trims right/bottom to 126 square and reconstructs a 42-square input. It does not invent HR references beyond the camera's captured pixels. The original capture enlarged with bicubic is saved as a stronger comparator for the 8× cases. Full-output review rejects reference crops above 512 square to avoid uncontrolled 8× allocation. The old comparison button still resizes to reference dimensions; it now labels the actual model scale correctly.

## Runtime and job management

`scripts/campaign_start.sh` queues CPU asset acquisition/audit (VGG19 about 548 MiB, AlexNet about 233 MiB, LPIPS calibration about 6 KiB), then a full-size CUDA update preflight, then a CPU dispatcher. The dispatcher submits 19 single-GPU jobs with `afterok` dependencies. The five preparatory models run independently where possible. The existing small 8× checkpoint does not wait for them. Each training job requests five days, four CPUs, and 48 GiB of host RAM. GPU choice and account can be supplied as Slurm options. Live `sbatch --test-only` checks the request before submission.

The worker forwards a warning three minutes before time limit. Python finishes the current effective batch and publishes a checkpoint. A pause exits 75; the shell requests `scontrol requeue` on the same job ID. Optimizers, discriminator, random state, partial epoch loss sums and deterministic data position are preserved. Manual SIGINT/SIGTERM requests are saved without automatic requeue. OS-level writer locks are released on process death. A hard kill can lose work since the last periodic checkpoint, but leaves the previous atomic checkpoint usable. Requeue permissions and actual scheduler behavior require verification on Unity; if requeue is rejected, the log shows it and the run remains resumable.

Failed preparation jobs leave dependent objectives waiting. After correcting an operational issue and requeueing a failed parent, Slurm may require dependent jobs' `Dependency=afterok:...` to be refreshed. Inspect jobs.json and scheduler state rather than blindly launching duplicate nodes. Ordinary resubmission skips IDs already recorded in jobs.json. A crash between Slurm accepting a job and recording its ID can require manual reconciliation by job name.

Do not update the shared source, plan, audited originals, VGG asset or parent checkpoints while jobs are running. Resume fingerprints cover training/model code, configuration, dataset/audit, parent, VGG, Torch version and device kind. Strict same-runtime CPU resume is tested; numerically identical results across different GPU architectures are not promised. The dataset audit rehashes and decodes every original once, then jobs check file size/mtime and manifest identity; deliberate same-stat file tampering is outside that operational check. Treat originals as immutable and repeat the CPU audit after moving or changing them, in a new campaign root if training already started.

## Continuation and repeated seeds

The same CLI `campaign submit --until-epoch 150` submits an extension wave for completed objective nodes only, with new job receipts and unchanged parent preparations. The original four learning-rate milestones are retained, so continuation uses 0.00000625 unless a separately configured minimum is higher. Do not edit the original schedule to extend a run: doing so changes resume identity. An individual `campaign run --until-epoch 150` can also resume a saved objective checkpoint. Review progress before choosing continuation duration; the initial 400,000 updates are a published-recipe starting point, not an asserted upper quality bound.

For confirmation runs, `campaign plan --seed NEW_SEED --candidates ID [ID ...]` makes a fresh plan containing only selected finalists and their required preparations. Use a separate campaign directory and the same data audit/VGG/original asset as appropriate. The CUDA preflight receipt must match that plan. This supports additional seeds without retraining all fourteen candidates unnecessarily.

Compact teacher-guided generators remain a follow-on experiment gated on identifying a generative model worth transferring. This campaign supplies those potential teachers and the evaluation path; it does not claim that distillation or RT1062 deployment has already succeeded.
