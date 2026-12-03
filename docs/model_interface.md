# Model and measurement contracts

## Embedded C16 residual core

| Item | Contract |
|---|---|
| Scene | Frozen 320×240 RGB source with confirmed native-scale ROI |
| Rectangle | Half-open `(x,y,width,height)`, clipped to the frame |
| PyTorch tensor | NCHW, normalized RGB `[0,1]` |
| TFLite tensor | NHWC, batch one, 64×64×3 input and 256×256×3 output |
| Output semantics | Signed normalized RGB residual |
| Reconstruction | Byte bicubic + residual ×255 × boundary fade, then rounding/clipping |
| Geometry | 64-pixel input tile, three-pixel halo, 58-pixel valid step |
| ROI fade | 16 output pixels at the outer ROI boundary |
| Exterior invariant | Raw desktop output remains equal to the chosen bicubic baseline outside ROI |
| Operations | Four convolutions, fused ReLU where exported, DepthToSpace |

Each artifact carries its own affine quantization. Use each artifact's own scale and zero point; do not copy quantization parameters from another model. The camera baseline explicitly accepts C16 and verifies its registry hash and geometry. A successful desktop export does not authorize arbitrary graph substitution in this camera implementation.

PyTorch PixelShuffle enumerates head channels as `[color,dy,dx]`; TensorFlow DepthToSpace expects `[dy,dx,color]`. Export permutes the final convolution filters and biases before conversion. Quantization rounds the normalized input through its actual scale/zero point, clips to signed INT8, and dequantizes output through its own parameters.

The shallow residual receptive field is 7×7 LR pixels. Width increases features but not context. New model architectures need explicit direct-RGB versus residual semantics, padding, scale, input layout, normalization, context, and full-versus-tiled agreement checks.

## Detector semantics

FOMO's center and score are not a measured head box or a calibrated correctness probability. The automatic camera mode selects the highest-scoring candidate and derives a fixed head region. Ground-truth box evaluation requires human-reviewed face bounds. Detection errors, absent model files and unreviewed scenes remain failures or missing evidence, never true negatives.

The reusable detector scorer accepts a list of truth objects with `scene_id`, `human_reviewed`, and `face_boxes`, and prediction objects with the same anonymous ID, `box_semantics=face_bounds`, and `boxes=[{"xywh":[x,y,w,h],"score":0.9}]`. It reports precision/recall, false-positive frame rate on no-face scenes and recall by source face width. Center-only outputs cannot use this box-scoring contract.

## Measurement boundaries

Model-file bytes are distinct from weight tensor bytes, tensor arena, MicroPython heap, native image buffers and physical peak memory. MAC counts cover convolutions and omit interpolation, activation, reordering, blending and copies. Desktop runtimes are not device latency predictions. Separate model loading, capture, detection, interpolation, inference, composition, JPEG encoding, transfer and complete elapsed time.

Compare raw buffers for edit localization. Comparing separately compressed JPEGs may show changes outside the edited ROI due to coding. A nonzero change count is not a quality metric. A sharper-looking face may contain generated texture rather than recovered true detail.


## CNN architectures

A convolution applies learned spatial filters to its input channels. A channel is one feature map. PixelShuffle rearranges channels into a wider and taller image; it does not learn filters itself. The word *block* below names an explicitly defined group of layers, not a synonym for one layer.

| Model | Feature channels | Repeated groups | Learned parameters | Output scale |
|---|---:|---|---:|---:|
| C16 | 16 | two additional feature convolutions | 5,904 | 4× |
| Small residual | 64 | sixteen two-convolution residual blocks | 1,554,499 / 1,665,283 | 3× / 8× |
| Large residual | 128 | thirty-two two-convolution residual blocks | 10,928,259 / 11,371,011 | 3× / 8× |
| Residual dense | 64 | twenty-three groups of three dense blocks | 16,919,555 / 17,030,339 | 3× / 8× |

C16 has three 3×3 feature convolutions, each followed by ReLU, then a 1×1 convolution producing 48 channels and a 4× PixelShuffle producing RGB. Its historical `blocks=2` setting counts the two feature convolutions after the first; these are not residual skip blocks. Its learned output is a correction added to bicubic RGB. One 64×64 tile costs 23,789,568 convolution multiply-accumulate operations, excluding interpolation, activation, rearrangement and blending. The retained INT8 model file is 11,152 bytes; this is not its runtime memory requirement. The C32 checkpoint is retained separately for identity training, outside the deployed-model registry list.

The residual desktop CNN begins with a 3×3 RGB-to-feature convolution. Each residual block applies 3×3 convolution, ReLU and another 3×3 convolution, then adds 0.1 times that result to the block input. A further 3×3 convolution and body skip follow the repeated blocks. A 3× model uses one convolution producing nine times as many channels and a 3× PixelShuffle. An 8× model uses three convolution/2×-PixelShuffle stages. A final 3×3 RGB convolution produces a correction added to the supplied bicubic image. Its zero-initialized final layer makes a newly constructed model start at bicubic exactly.

Each dense block applies five 3×3 convolutions: the first four produce 32 new channels each, concatenating earlier features; the fifth returns the main channel width. It adds a correction scaled by 0.2. Three dense blocks sit inside another skip path scaled by 0.2. The enlargement stages use PixelShuffle and leaky ReLU. This family is inspired by ESRGAN, while its correction interface and enlargement layers differ from the official Real-ESRGAN reference. These checkpoint layouts are distinct and must not be loaded interchangeably.

## Desktop inputs, crops and outputs

Desktop generators use normalized RGB NCHW tensors and a bicubic RGB tensor at the output dimensions. Training uses nominal 128×128 inputs: 3× targets are 384×384, and 8× targets 1024×1024. Inference accepts other spatial sizes; the saved scale remains fixed. A callable predictor returns an H×W×3 normalized correction with dimensions equal to the input multiplied by that scale. `reconstruct()` adds correction ×255 to byte bicubic, rounds and clips to byte RGB.

YuNet returns face bounds and five landmarks on the desktop. The crop plan can rotate and resample a square using eye alignment, reflecting borders when needed for aligned C16. Controlled reconstruction instead extracts an unrotated square of original pixels entirely inside the source. It rounds that square down to a multiple of eight for existing matched comparisons. Full-output review does not require that alignment; its 3× case trims only the right/bottom edges to a multiple of three. A model's enlargement factor and the deliberate input-reduction factor are different quantities.

## Campaign training and selection

The frozen manifests contain 20,000 training images, 100 validation images and 100 reserved test images; the smaller retained membership has 5,000 nested training members. Original preparation and campaign audit exclude the test split. Training uses bicubic observations without added blur, noise or JPEG. The 8× campaign mixes direct 1024→128 reduction and two-stage 1024→256→128 reduction equally in expectation. This controlled observation model does not reproduce every camera degradation.

All objectives within a family/scale start from the same prepared weights and seed. Pixel training minimizes RGB L1. Perceptual training adds VGG19 feature L1 with weight 1, using frozen pre-activation conv2_2 and conv5_4 features. These features measure patterns learned for image recognition; they are a training signal, not HR truth. Feedback averages a global view and a native-resolution patch, each at most 256 pixels square. GAN training adds conditional hinge adversarial feedback with weight 0.1, ramped over five objective epochs. The training-only discriminator takes RGB concatenated with the same bicubic condition, then applies four spectral-normalized strided 3×3 convolutions with leaky ReLU and a logit head.

Adam uses beta values 0.9 and 0.99. Generator gradient norm is clipped to 1 and discriminator norm to 10. Microbatch one with accumulation two gives effective batch two. Evaluation uses an exponential moving average of generator weights with decay 0.999. VGG and the discriminator are not required for inference. AlexNet LPIPS with the authors' calibrated weights supplies an independent validation metric; lower means closer to the reference, not proof that generated details are true.

Shared reconstruction preparations reduce learning rate after five validation epochs without a relative 0.1% L1 improvement, from 0.0001 down to 0.000001. At that floor they may stop after the same patience, but not before ten epochs. Objective runs use 400,000 updates initially, halving learning rate at 50,000, 100,000, 200,000 and 300,000 updates. At 20,000 examples and batch two this is forty epochs. The terminal label is `schedule_complete`, not convergence; saved optimizer, discriminator, EMA and sampler state support continuation. Separate L1, feature and LPIPS best checkpoints prevent one score from silently determining every selection.

Reconstruction pretraining, EMA and substantial update schedules follow established SR practice, including [BasicSR's modified SRGAN recipe](https://github.com/XPixelGroup/BasicSR/blob/master/options/train/SRResNet_SRGAN/train_MSRGAN_x4.yml) and [Real-ESRGAN's recipe](https://github.com/xinntao/Real-ESRGAN/blob/master/options/train_realesrgan_x4plus.yml). The conditional hinge discriminator, global/patch feature calculation and full-face batch size are project adaptations. Matching their update counts does not make this training identical to those recipes.

## Compatibility boundaries

Inference checkpoint keys and tensor shapes for C16 and desktop generators remain stable. Training resumes additionally require the original code, configuration, data audit, parent weights, assets and runtime identity. Changed source must not overwrite a live training checkout. The retained baseline trainer and identity-aware code are separate from the generative campaign; this refactor does not connect or change that identity work.
