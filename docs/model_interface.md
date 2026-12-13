# Model and measurement contracts

## Architectures

| Model | Feature channels | Blocks | Parameters (3× / 8× unless noted) | Scale |
|---|---:|---|---:|---|
| C16 | 16 | 3 feature convolutions | 5,904 | 4× |
| Small residual | 64 | 16 two-convolution residual blocks | 1,554,499 / 1,665,283 | 3× / 8× |
| Large residual | 128 | 32 two-convolution residual blocks | 10,928,259 / 11,371,011 | 3× / 8× |
| Residual dense | 64 | 23 groups of 3 dense blocks | 16,919,555 / 17,030,339 | 3× / 8× |

All models predict RGB corrections added to bicubic enlargement. C16 uses three 3×3 convolutions with ReLU, a 1×1 convolution and 4× PixelShuffle. The larger residual models use a body skip and scaled block skips (0.1); the dense models concatenate features within five-convolution blocks and use skips scaled by 0.2. The 3× head uses one shuffle; the 8× head uses three 2× shuffles. PixelShuffle rearranges channels into spatial positions. The dense family draws on ESRGAN but uses its own checkpoint layout.

## C16 interface

| Item | Contract |
|---|---|
| Source | 320×240 RGB, half-open ROI `(x,y,width,height)` |
| PyTorch | NCHW normalized RGB `[0,1]` |
| TFLite | NHWC, 1×64×64×3 → 1×256×256×3 |
| Output | Signed normalized RGB correction |
| Composition | Bicubic bytes + correction × 255 × boundary fade; round and clip |
| Tiles | 64-pixel input, 3-pixel halo, 58-pixel step |
| ROI fade | 16 output pixels |

C16's receptive field is 7×7 input pixels. A tile uses 23,789,568 convolution MACs; the retained INT8 file is 11,152 bytes. Outside the ROI, raw desktop pixels equal bicubic. The camera verifies the model hash and geometry. Use the artifact's own quantization scale and zero point. Export rearranges PyTorch `[color,dy,dx]` channels into TensorFlow `[dy,dx,color]` order.

## Desktop and split GAN interfaces

Desktop models take normalized NCHW RGB and bicubic RGB at output dimensions. Nominal inputs are 128×128; targets are 384×384 or 1024×1024. The output is a normalized correction. The split C64/B16 INT8 model retains the same correction function; see [split inference](split_inference.md).

YuNet provides face bounds and five landmarks. Aligned C16 rotates/resamples a square using eye alignment; restoration tests extract an unrotated square inside the photograph. A model's scale and the deliberate reduction factor are independent. Camera-mode manual selection differs from the standalone FOMO center detector, which estimates a region from a center and score rather than measured face bounds.

For detector evaluation, truth records contain `scene_id`, `human_reviewed` and `face_boxes`; predictions contain the same ID, `box_semantics=face_bounds` and `boxes` with `xywh` and `score`. The scorer reports precision, recall, false positives on no-face scenes and recall by face width. Center-only predictions do not meet this contract.

## Training

The manifests specify 20,000 training, 100 validation and 100 reserved test images; the smaller training split contains 5,000 nested members. Training uses bicubic observations, with equal expected use of direct and two-stage reduction for 8×. Matched objectives share initialization and seed.

Pixel loss is RGB L1. Perceptual training adds VGG19 feature L1 (weight 1, conv2_2 and conv5_4). GAN training adds conditional hinge adversarial loss (weight 0.1, ramped over five epochs); the discriminator receives RGB and bicubic context. VGG and the discriminator are not inference dependencies. Adam uses betas 0.9/0.99, gradient clipping 1/10, effective batch two and EMA decay 0.999. Validation uses L1 and AlexNet LPIPS.

Reconstruction preparation reduces learning rate after five validations without 0.1% relative L1 improvement, from 0.0001 to 0.000001, with at least ten epochs before stopping. Objective training starts with 400,000 updates, halving learning rate at 50k, 100k, 200k and 300k. Saved state supports continuation. A completed schedule is not a convergence result. Keep active training checkouts unchanged; resume checks include source and runtime identity.

References: [BasicSR SRGAN recipe](https://github.com/XPixelGroup/BasicSR/blob/master/options/train/SRResNet_SRGAN/train_MSRGAN_x4.yml), [Real-ESRGAN recipe](https://github.com/xinntao/Real-ESRGAN/blob/master/options/train/realesrgan_x4plus.yml).

## Measurements

Report model-file bytes, tensor arena, heap and image buffers separately. MACs exclude interpolation, activation, rearrangement and transfer. Desktop timing does not measure camera latency. Compare raw buffers for edit localization; JPEG can change pixels outside the ROI. Sharpness and pixel differences do not establish recovered detail.
