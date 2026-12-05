# Identity-aware GAN training

The identity study fine-tunes existing 3× and 8× GANs. It changes training feedback, not the generator architecture or inference API. The large residual CNNs have 128 channels and 32 two-convolution blocks: 10,928,259 parameters at 3× and 11,371,011 at 8×.

## Comparisons

| Method | Identity feedback added to the existing GAN objective |
|---|---|
| `none` | No identity feedback; controls for additional training |
| `conventional` | Cosine distance between the generated face and its HR original |
| `bounded` | A penalty only when generated-face similarity falls below the pixel model's similarity |
| `shuffled` | The bounded loss with another face's threshold; tests whether assigning each threshold to its own face matters |
| `bicubic` | The bounded loss with a bicubic threshold; tests whether the trained pixel model adds value |
| `downscaled` | Cosine distance between the low-resolution input and generated image after both are reduced to 64 pixels |

For normalized face embeddings, similarity is their dot product. If the pixel model scores 0.86 and the GAN scores 0.78 against the original, the bounded penalty is 0.08. A GAN score of 0.88 gives no penalty. This is a training incentive, not an identity guarantee.

The downscaled control adapts the identity term in Dong et al., *Unpaired Face Restoration via Learnable Cross-Quality Shift*. It uses FaceNet instead of their ArcFace and the TinySR paired GAN instead of their full restoration method. It is a loss-design comparison, not a reproduction of their complete system.

## Starting point and training

`campaign identity-plan` freezes each scale's completed original GAN checkpoint and its pixel model's best-L1 checkpoint. All six methods within a scale begin with identical raw generator, EMA generator and discriminator weights. Both Adam optimizers restart; counters begin at zero and the saved initialization update is reported separately. Sample order, augmentations, GAN losses and initial learning rate match within the group.

The supplied launcher creates twelve independent single-GPU jobs. It reuses the original dataset, CPU audit, VGG and LPIPS assets. It downloads approximately 218 MiB of FaceNet weights and copies shared starting checkpoints, without copying dataset images.

The identity coefficient defaults to 0.05 for the five identity-loss methods. This is an exploratory setting, not a tuned optimum. Compare validation trade-offs, tune competing losses fairly, and repeat decisive comparisons across seeds before making research claims.

Inspect the initial independent identity scores before interpreting later gains. If the pixel model rarely preserves identity better than the GAN, the bounded loss can remain mostly inactive. That would weaken the premise for the proposed method; the implementation alone establishes no novel result.

Use `facenet-pytorch==2.5.3` in an isolated environment. The wrapper loads only its recognizer module, avoiding the package's unrelated detector and torchvision imports. Training uses frozen VGGFace2 weights. Evaluation uses separately trained CASIA-WebFace weights of the same architecture. This separates optimization from evaluation weights but does not remove shared architecture or dataset biases.

Aligned FFHQ squares are resized to 160×160 and normalized using the recognizer's fixed RGB transform. No new detection or landmark alignment is applied. The SR model still receives 128×128 inputs and produces 384×384 or 1024×1024 outputs. Pixel references are evaluated online on the actual augmented inputs; no stale augmentation-dependent score cache is used.

Training is open-ended at the inherited final learning rate. There is no new fixed-update endpoint or automatic claim of convergence. Review validation histories, gradient magnitudes and image panels; use `campaign control` for a saved stop. Five-day Slurm allocations use the existing checkpoint/requeue mechanism.

## Results and storage

Each run exports PSNR, LPIPS, independent identity similarity, pixel/bicubic identity controls and identity shortfall in `metrics_only.zip`. Similarity is higher-is-better; shortfall and LPIPS are lower-is-better. The decline fraction uses a per-face one-percent crop diagnostic as a framing tolerance. It is not a calibrated face-verification threshold. Per-face scores remain in `local_only/identity/` for paired analysis.

`best_identity.pt` and `best_lpips.pt` are separate selections. A higher identity score does not justify smoothing away useful texture. Use held-out images and blinded visual review alongside numeric scores. The current validation split supports model selection; a final test comparison and repeated seeds are still required for a strong conclusion.

Keep the initial, latest three, best-identity and best-LPIPS reviews, plus checkpoints at epochs 1, 2, 4, 8, … and 10, 20, 40, 80, …. This supports matched comparisons with slower storage growth. Full optimizer recovery uses `last.pt`.

The existing C32 identity code and legacy training engine are separate and unchanged.

## References

- [FaceNet implementation and pretrained models](https://github.com/timesler/facenet-pytorch)
- [Dong et al., downscaled identity loss](https://openaccess.thecvf.com/content/CVPR2022W/NTIRE/papers/Dong_Unpaired_Face_Restoration_via_Learnable_Cross-Quality_Shift_CVPRW_2022_paper.pdf)
- [Chen et al., teacher-bounded regression](https://proceedings.neurips.cc/paper/6676-learning-efficient-object-detection-models-with-knowledge-distillation.pdf)
