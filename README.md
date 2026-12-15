# TinyFaceSR

**Face super-resolution for compact cameras.**

TinyFaceSR reconstructs faces in low-resolution photographs using neural networks. It runs a 1.67-million-parameter GAN generator directly on the [OpenMV Cam RT1062](https://openmv.io/products/openmv-cam-rt), enlarging a 128 × 128 face to 1024 × 1024. The desktop application supports inference on both the camera and a computer. The repository includes the code used to train, evaluate and adapt the models to embedded hardware.

![Comparison of a low-resolution face, bicubic interpolation, TinyFaceSR INT8 and the reference](docs/images/readme/reconstruction.png)

*From left to right: 64 × 64 input, bicubic reconstruction, TinyFaceSR INT8 and reference. The model produces a 512 × 512 image, resized here to 256 × 256 to match the reference.*

[Getting started](#getting-started) · [Neural networks and training](#neural-networks-and-training) · [Running the GAN on the camera](#running-the-gan-on-the-camera) · [Research and evaluation](#research-and-evaluation)

## Using TinyFaceSR

The OpenMV captures 320 × 240 photographs and streams a live preview over USB. In the desktop viewer, users can take or open a photograph, select a face, choose a model and switch between the original image and the result.

- **Camera inference:** The camera runs the INT8 generator and reconstructs the enlarged face. The desktop application receives and saves the finished image.
- **Desktop inference:** PyTorch runs 3× and 8× models on a CPU or CUDA GPU. OpenCV's YuNet detector locates faces and identifies facial landmarks that the application uses to align them. Users can also select faces manually and process local JPEG or PNG files.

The camera runs a MicroPython application that handles image capture and storage, including scheduled captures without a connected computer. The Tkinter viewer sends commands over USB serial and uses sequence identifiers to match responses to commands and SHA-256 hashes to check for corruption. Original photographs are stored separately from reconstructed images.

## Neural networks and training

The networks learn what to add to a bicubic enlargement rather than reconstructing the entire image from scratch. The generator extracts features at the input resolution, enlarges them and predicts an RGB correction to add to the bicubic image.

| Generator | Feature channels | Network body | 3× parameters | 8× parameters |
| --- | ---: | --- | ---: | ---: |
| Compact residual | 64 | 16 residual blocks | 1.55M | 1.67M |
| Large residual | 128 | 32 residual blocks | 10.93M | 11.37M |
| Residual dense (ESRGAN-inspired) | 64 | 23 groups of 3 dense blocks | 16.92M | 17.03M |

The compact 8× generator has 38 convolutions and 85% fewer parameters than the large 8× residual model. It extracts features at 128 × 128, then doubles their width and height three times to reach 1024 × 1024.

![Compact 8× generator architecture showing the feature extractor, long skip connection, three upsampling stages and bicubic residual addition](docs/images/readme/generator-architecture.png)

Each residual block uses two 3 × 3 convolutions to compute a correction, scales it by 0.1 and adds it to the input. Each upsampling block uses a convolution to expand 64 channels to 256. PixelShuffle rearranges these values into neighboring pixels, doubling the width and height and returning the channel count to 64.

<details>
<summary>Residual and upsampling block diagrams</summary>

![Residual block with two convolutions, ReLU, scaling and a skip connection; upsampling block with convolution and PixelShuffle](docs/images/readme/generator-blocks.png)

</details>

Training pairs come from [Flickr-Faces-HQ (FFHQ)](https://github.com/NVlabs/ffhq-dataset): a reduced face serves as the input and the original as the target. The dataset manifests define 20,000 training images, 100 validation images and 100 test images, with a 5,000-image subset for smaller experiments.

The experiments compare three training objectives:

- **Pixel loss:** Penalizes differences between the reconstructed and reference RGB values.
- **Perceptual loss:** Also compares features extracted from both images by VGG19, encouraging the generator to reproduce image structure and texture.
- **Adversarial loss:** Adds feedback from a discriminator trained to distinguish generated images from real ones.

Only the generator runs during inference. Training uses Adam, learning-rate schedules, exponential moving averages of model weights and resumable checkpoints. Slurm scripts schedule dependent GPU jobs and collect results at matched training steps for comparison.

## Running the GAN on the camera

The compact generator was exported as a 1.68 MiB TensorFlow Lite INT8 model. Each quantized weight or activation occupies one byte instead of four. The model fits in flash. The challenge is finding enough RAM for the intermediate feature maps.

The OpenMV has 32 MiB of physical RAM and a measured firmware heap of 8.07 MiB. Without tiling, the final upsampling stage alone produces a 1024 × 1024 × 64 INT8 feature map occupying 64 MiB.

<p align="center">
  <img src="docs/images/readme/memory-budget.png" width="620" alt="Memory comparison: 64 MiB full feature array, 32 MiB physical RAM and 8.07 MiB firmware heap">
</p>

To run the model within the available memory, we split the generator into two parts before the first upsampling stage:

1. The camera extracts the features for the entire 128 × 128 input and saves the 1 MiB feature map. It then releases the first model before loading the upsampling head.
2. The upsampling head processes 64 windows in sequence. Each window is 20 × 20, with a 16 × 16 center and surrounding pixels that supply the context needed by the convolutions.
3. The camera keeps the corresponding 128 × 128 output from the center of each window, joins the pieces and adds the resulting correction to the bicubic image.

| Measurement | Result |
| --- | ---: |
| Largest feature array without tiling | 64 MiB |
| Largest feature array with tiling | 1.56 MiB |
| Measured feature-extractor tensor arena | 5.02 MiB |

Tiling reduces the largest feature array by a factor of 41. In all eight tests, the whole-image and tiled implementations produced identical INT8 corrections and final RGB pixels. The camera can also read model weights directly from flash rather than copying them into RAM.

![Reference, bicubic reconstruction, whole-image INT8 and tiled INT8 reconstruction](docs/images/readme/tiled-inference.png)

*From left to right: reference, bicubic reconstruction, whole-image INT8 and tiled INT8.*

The [conversion code](docs/deployment.md) transfers PyTorch weights to TensorFlow and accounts for differences in PixelShuffle and DepthToSpace channel ordering. It compares the floating-point outputs before INT8 conversion. At load time, the runtime checks model hashes, tensor shapes and quantization parameters against the model manifests. See [split inference](docs/split_inference.md) and [model storage in flash](docs/rom_models.md).

## Research and evaluation

### Quantization and model compression

Comparing PyTorch FP32 with TensorFlow Lite FP32 tests the conversion between frameworks. Comparing the two TensorFlow Lite outputs isolates the effect of quantization.

![Reference, 64 × 64 input and bicubic reconstruction](docs/images/readme/quantization-inputs.png)

*Reference · 64 × 64 input · Bicubic*

![PyTorch FP32, TFLite FP32 and TFLite INT8 reconstructions](docs/images/readme/quantization-outputs.png)

*PyTorch FP32 · TensorFlow Lite FP32 · TensorFlow Lite INT8. The 512 × 512 model outputs are shown at the 256 × 256 reference resolution.*

The [quantization study](docs/quality_study.md) compares ordinary fine-tuning, quantization-aware training (QAT), knowledge distillation and their combination, keeping the compact architecture fixed. QAT simulates rounding and scaling during training so the weights can adapt to integer inference. Distillation adds the output of a larger generator as a training target. We kept the original compact GAN because it scored better on LPIPS.

### Preserving facial identity

Matching RGB values does not guarantee that a reconstruction preserves the features that distinguish one face from another. We trained two networks using FaceNet to represent the reconstructed and reference faces as 512-dimensional embeddings. We add the cosine distance between the embeddings, multiplied by 0.05, to the RGB L1 loss. FaceNet’s weights stay fixed during training, and the network is not needed during inference.

<p align="center">
  <img src="docs/images/readme/identity-training.png" width="400" alt="Identity loss training: reconstructed and reference faces pass through frozen FaceNet, and the cosine loss between their embeddings updates the super-resolution network">
</p>

| Model | Cosine loss reduction (VGGFace2) | Cosine loss reduction (CASIA-WebFace) |
| --- | ---: | ---: |
| C32 4× INT8 (20,976 parameters) | 16.36% | 15.59% |
| C64 8× FP32 (1,665,283 parameters) | 15.27% | 10.73% |

Both models reduce identity loss relative to their L1-only baselines, including when tested with a separately trained FaceNet model. The C32 results show that the improvement survives INT8 conversion.

![Identity-aware reconstruction compared with low-resolution input, bicubic, L1-only reconstruction and ground truth](docs/images/readme/identity-reconstruction.png)

*Example from the C32 INT8 experiment. VGGFace2 and CASIA scores in the image are cosine similarities (higher is better).*

### Inference speed and model evaluation

The [execution research](docs/execution_speed.md) explores two alternatives to tiling. A C++17 streaming implementation keeps three rows per convolution stage instead of full feature maps, using 585,728 bytes of row buffers. A floating-point experiment folds the linear interior of the upsampling head into one 5 × 5 convolution and an 8× shuffle, reducing its theoretical convolution cost from 52.55 to 5.03 GMAC.

To test reconstruction quality, we reduce a reference image, run super-resolution and resize the output to the reference dimensions. L1 and PSNR measure differences in pixel values, SSIM measures structural similarity, and LPIPS compares learned image features. We compare TinyFaceSR with bicubic interpolation, Real-ESRGAN and CodeFormer on the same images. Reviewers can also choose which result they prefer and flag visible artifacts.

Other tests measure face detection accuracy and check that model conversion preserves the expected output. On the camera, diagnostics record memory use and time spent on inference, image composition and transfer separately. See the [evaluation guide](docs/operations.md#review-models) and [whole-face quantization review](docs/quantized_faces.md).

## Getting started

Install Python 3.10 or later with Tkinter and [PyTorch](https://pytorch.org/get-started/locally/). From the repository root on Windows:

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -e ".[camera,faces,metrics,test]"
```

On Linux, use `.venv/bin/python` in place of `.venv/Scripts/python.exe`.

### Desktop inference

```powershell
.venv/Scripts/python.exe -m tinysr camera fetch-detector
.venv/Scripts/python.exe -m tinysr camera view --backend desktop
```

Open an image, select a face and choose a checkpoint from `models/library/`.

### Camera inference

Install the [camera application](docs/camera_service.md) and [split 8× model](docs/tiled_viewer.md) on an OpenMV Cam RT1062 running firmware 5.0.1 or newer with raw signed INT8 callbacks. Close OpenMV IDE and launch the viewer:

```powershell
.venv/Scripts/python.exe -m tinysr camera view
```

Take or open a photograph, select a face and choose **Small GAN 8× (camera)**. The viewer saves reconstructed faces in `work/camera_gan_results/`.

## Repository and documentation

| Path | Contents |
| --- | --- |
| [`src/tinysr/`](src/tinysr/) | Models, training, conversion, evaluation, camera software and CLI |
| [`configs/`](configs/), [`data/manifests/`](data/manifests/) | Experiment configuration and dataset splits |
| [`models/`](models/), [`scripts/`](scripts/) | Model files and experiment launchers |
| [`requirements/`](requirements/), [`tests/`](tests/) | Dependencies and automated tests |
| [`docs/`](docs/) | Technical documentation and operating instructions |

The [operations guide](docs/operations.md) covers training, evaluation and conversion. See [model interfaces](docs/model_interface.md) for architecture details and [the camera viewer guide](docs/tiled_viewer.md) for installation and use. Run `python -m tinysr --help` in the installed environment for the full list of commands, including model audits.

## References

[FFHQ / StyleGAN](https://arxiv.org/abs/1812.04948) · [ESRGAN](https://arxiv.org/abs/1809.00219) · [BasicSR](https://github.com/XPixelGroup/BasicSR) · [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) · [OpenMV](https://docs.openmv.io/)

FFHQ is distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); individual photographs retain their respective licenses. The figures come from the TinyFaceSR project presentation.
