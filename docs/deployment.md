# Measure deployment costs

## Profile and convert

```sh
python -m tinysr.evaluation.deployment profile --output work/deployment_cost
python -m tinysr.evaluation.deployment prepare --checkpoint CHECKPOINT --images FFHQ_DIRECTORY --output work/deployment_bridge
```

The profile traces tensor shapes and convolution MACs without full tensor allocation. It reports parameter sizes and context margins, not peak device RAM. The bridge uses 40 deterministic calibration images and eight separate numerical checks, with 16-pixel patches from nominal 128-pixel inputs.

In a separate TensorFlow CPU 2.20.0 environment with the project installed:

```sh
python -m tinysr.conversion.face --bridge work/deployment_bridge --output work/deployment_conversion
```

The converter transfers weights, rearranges PixelShuffle filters for DepthToSpace, checks FP32 agreement and writes full-INT8 TFLite correction models. It rejects float parity errors above 0.0001 and floating tensors in the integer graph. Bicubic addition remains outside the network. Patch comparisons measure conversion, not complete-face quality; see [quantized faces](quantized_faces.md).

## Measure C16 on the camera

Close viewer and IDE. Install the verified C16 model at `/TinyFaceSR/models/c16-4x.tflite`.

```sh
python -m tinysr.evaluation.deployment camera --output work/deployment_camera
```

The probe checks model identity, loads it and runs one warmup plus three synthetic predictions. It reports arena, file bytes, heap, input fill and prediction time. Firmware output conversion is included in prediction time; image preprocessing, composition and saving are excluded. Use `--model CAMERA_PATH --local-model LOCAL_TFLITE --timeout SECONDS` for another installed model. The tool does not install files. Reconnect afterward. Share only `metrics_only.zip`.
