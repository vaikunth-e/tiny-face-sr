# Desktop quality-model plan — v2

**Status:** Initial RRDB reference execution and the one-scene overall review completed. The broader v1.2.0 [quality screen](quality_screen.md) is implemented; new pretrained candidate execution remains pending.

First establish very good desktop images without an embedded model-storage, latency or operator ceiling. Keep RealESRGAN as a measured development reference and test HAT-L reconstruction, standard/sharper HAT GAN, CodeFormer face restoration at two fidelity settings and SUPIR diffusion restoration. These compare complete pretrained systems; they do not isolate architecture or loss effects. No generative family is excluded merely because it is generative.

Assess fine-detail visibility separately from overall preference, facial resemblance and artifacts. Use the same frozen input, confirmed ROI and comparison background. Preserve raw predictions, exact checkpoint identities, settings and failures locally. Distinguish computational failures from image-quality failures. Larger desktop models are references, not deployment promises.

Use known-reference validation controls to investigate reconstruction fidelity, acknowledging their simplified degradation and possible overlap with upstream pretraining. If available pretrained systems still miss important features, investigate camera-matched data/degradation and fine-tuning before concluding model size is the limitation. GAN and perceptual training remain available when justified by evidence.

Preserve frozen FFHQ partitions and keep the test split out of model selection. Development scenes used to choose architecture/settings cannot become unseen confirmation. Evaluate selected settings on a separately frozen camera set. Report wins/ties/losses, artifacts, facial geometry, hair/skin/eye detail and failure examples. Synthetic PSNR/SSIM is complementary; absent aligned camera HR, generated texture is not measured recovery.

A comparison of pretrained systems does not isolate loss-function effects because training histories differ. Domain degradation recipes are hypotheses. Change one factor at a time where causal interpretation matters. Profile data loading, transfer, training and validation separately; using CUDA alone does not guarantee wall-clock improvement.

Once quality is useful, measure file storage, live tensor/buffer memory, operators and actual camera latency. A practical model can be deployed directly. Otherwise evaluate INT8/PTQ/QAT, dense channel pruning plus fine-tuning, efficient architecture changes, or distillation. Pruning is one tool and does not guarantee an arbitrary model can fit. Unstructured zeros do not imply acceleration with dense kernels.
