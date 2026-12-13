# Identity-aware GAN training

This research compares training losses on the existing large residual 3× and 8× generators. The architecture and inference interface remain unchanged.

| Method | Additional loss |
|---|---|
| `none` | None; controls for extra training |
| `conventional` | Cosine distance to the original face embedding |
| `bounded` | Penalty for similarity below the pixel model's score |
| `shuffled` | Bounded loss with another face's threshold |
| `bicubic` | Bounded loss using bicubic's threshold |
| `downscaled` | Cosine distance between input and output reduced to 64 pixels |

For example, a pixel-model similarity of 0.86 and GAN similarity of 0.78 produce a bounded penalty of 0.08. A score of 0.88 produces zero. This is a loss comparison, not a guarantee of identity preservation.

## Run

Use `facenet-pytorch==2.5.3` in an isolated environment. `campaign identity-plan` freezes the original GAN and best-L1 pixel checkpoints. The launcher `scripts/campaign_identity_start.sh` creates twelve single-GPU jobs using the existing campaign data and assets; see [Operations](operations.md). Each scale's six arms share initialization, sample order and GAN losses. Optimizers restart; the identity coefficient is 0.05. Training uses frozen VGGFace2 embeddings and evaluation uses CASIA-WebFace weights. Aligned inputs are resized to 160×160 for the loss. The generator still uses 128×128 inputs.

Training is open-ended at the inherited final learning rate. Use `campaign control` for checkpointed stopping. Compare PSNR, LPIPS, independent embedding similarity and shortfall, alongside image panels. `best_identity.pt` and `best_lpips.pt` are separate selections; `last.pt` supports full resume. Per-face scores remain local. These validation comparisons do not establish test-set performance or recognition accuracy.

References: [FaceNet implementation](https://github.com/timesler/facenet-pytorch), [downscaled identity loss](https://openaccess.thecvf.com/content/CVPR2022W/NTIRE/papers/Dong_Unpaired_Face_Restoration_via_Learnable_Cross-Quality_Shift_CVPRW_2022_paper.pdf), [teacher-bounded regression](https://proceedings.neurips.cc/paper/6676-learning-efficient-object-detection-models-with-knowledge-distillation.pdf).
