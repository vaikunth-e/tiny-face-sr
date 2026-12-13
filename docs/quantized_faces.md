# Compare quantized outputs on complete faces

This review tests the existing FP32 and INT8 exports on complete FFHQ photographs rather than isolated calibration patches. Preparation verifies the checkpoint and reproduces the original conversion witnesses. The default reduces two 1024×1024 photographs to 128×128 and restores each to 1024×1024. The selected images are outside quantization calibration, not necessarily outside training.

## Run

In the PyTorch environment:

```sh
python -u -m tinysr.evaluation.quantized_faces prepare --checkpoint CHECKPOINT --images FFHQ_DIRECTORY --conversion CONVERSION_DIRECTORY --output NEW_REVIEW_DIRECTORY
```

The conversion directory contains `bridge/bridge.json`, `bridge/bridge.npz`, `export/fp32.tflite`, `export/int8.tflite` and `export/report.json`. In the TensorFlow environment:

```sh
python -u -m tinysr.evaluation.quantized_faces review --conversion CONVERSION_DIRECTORY --output NEW_REVIEW_DIRECTORY
```

The review resizes interpreter inputs in memory, checks FP32 parity within 0.0255 RGB intensity levels and runs the integer graph without recalibration. Use `--count 1` or `--input-side 64` for smaller checks.

## Results

`local_only/sample_XXX/comparison.png` shows the reference, reduced input, bicubic, PyTorch FP32, TFLite FP32 and TFLite INT8. Open individual PNGs at native resolution. `report.json` reports numerical conversion error, L1 and PSNR. These measure desktop pixel agreement, not camera speed or perceptual truth. `dataset_review.zip` includes images; `metrics_only.zip` contains numerical results alone.
