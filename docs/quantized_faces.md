# Compare quantized outputs on complete faces

The conversion review's 16-pixel inputs contain small pieces of an FFHQ image. They check whether model conversion changes those pieces, but cannot show whether a complete face looks convincing. This review reads the complete source images and reuses the saved exports.

## What runs

Preparation uses PyTorch and the maintained FaceSR inference code. It verifies the checkpoint against every weight in the existing conversion bridge, then finds the original images used for the bridge's evaluation patches. It reproduces those patches exactly before accepting their complete source images. These images were excluded from quantization calibration; this does not establish that they were excluded from model training.

The default selects two complete 1024x1024 FFHQ photographs, reduces each to 128x128 with bicubic interpolation, and runs the model once on each complete reduced image. Its native 8x output is 1024x1024. No face region is cropped out and no image tiles are stitched together. Only these selected images and their review products are saved; the source dataset is read in place.

The TensorFlow phase loads the existing FP32 and INT8 TFLite files. It checks an original patch result, then resizes each interpreter's input to 128x128 in memory. It does not rewrite the model files. The FP32 result must match PyTorch within 0.0255 of one RGB intensity level before the INT8 review proceeds. An unsupported resize or failed parity check stops the review rather than substituting another model.

Quantization calibration and its numerical ranges remain unchanged. Whole-face execution can expose errors that tiny patches did not. A poor INT8 result would justify investigating those errors and, potentially, recalibrating on complete faces.

## Commands

Use the existing PyTorch environment for preparation:

```shell
python -u -m tinysr.evaluation.quantized_faces prepare --checkpoint CHECKPOINT --images FFHQ_DIRECTORY --conversion CONVERSION_DIRECTORY --output NEW_REVIEW_DIRECTORY
```

`CONVERSION_DIRECTORY` contains `bridge/bridge.json`, `bridge/bridge.npz`, `export/fp32.tflite`, `export/int8.tflite` and `export/report.json`. The numbered FFHQ directory must match the one used for that conversion. Preparation defaults to `--count 2 --device auto --input-side 128`. Automatic device selection uses CUDA when available. The separate TensorFlow environment runs:

```shell
python -u -m tinysr.evaluation.quantized_faces review --conversion CONVERSION_DIRECTORY --output NEW_REVIEW_DIRECTORY
```

This phase uses two CPU threads by default. Both phases print their current stage and an elapsed-time message every 15 seconds during long operations. Those messages show that the process is alive; they are not a percentage-complete estimate.

Complete-face inference is much more expensive than a 16-pixel patch. The maintained large residual model performs about 364 billion convolution multiply-accumulate operations for one 128-pixel input. CPU inference can take a while and the floating-point graph can need several GiB of available RAM. `--count 1` halves the number of samples. An explicit `--input-side 64` instead tests a complete face reduced to 64x64 and restored to 512x512; it is a smaller-resolution test, not the default 1024-pixel review.

## Outputs

Each `local_only/sample_XXX/comparison.png` contains these panels:

| Top row | Bottom row |
| --- | --- |
| Original 1024x1024 FFHQ photograph | PyTorch FP32 output |
| Reduced model input, enlarged with nearest-neighbor interpolation | TFLite FP32 output |
| Bicubic enlargement of the model input | TFLite INT8 output |

Panels are displayed at 512 pixels wide. Open the separate PNG files to examine the original photograph and outputs at their saved resolutions. `reference.png` is the photograph resized to the native output dimensions; with the default input size it is identical to `original.png`.

`report.json` records conversion differences before RGB rounding and reconstruction L1/PSNR against the reference. PSNR measures pixel agreement, not whether generated detail looks convincing. These are desktop measurements, not camera timing or proof that the model fits the camera.

`dataset_review.zip` includes the selected FFHQ images, comparison sheets, individual rendered PNGs and the report. `metrics_only.zip` includes only the report. Neither archive includes checkpoint files, the source directory path or the saved NumPy corrections used between phases. This tool accepts numbered FFHQ source images; it does not read the viewer's camera photo folders.
