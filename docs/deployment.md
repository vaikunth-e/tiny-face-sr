# Measure camera deployment costs

These tools inspect the existing architectures, convert trained desktop generators and benchmark an installed camera model. They do not train models, change the viewer, replace camera boot files or install desktop models on the camera.

## Shape and calculation report

Run `python -m tinysr.evaluation.deployment profile --output work/deployment_cost` with the existing PyTorch environment. The report covers C16 and the maintained large residual 8x and dense 3x architectures. PyTorch's meta device traces shapes without allocating full image tensors.

Convolution MACs count multiply-accumulate operations; interpolation, activations, rearrangement and transfer are excluded. INT8 parameter bytes are approximate because biases, quantization metadata and file overhead use additional space. The largest unfused tensor is not a measured total peak or an arena estimate.

The context margin is a conservative calculation of how far surrounding input pixels can affect an output. A tile must be wider than twice that margin to have an interior independent of artificial tile-edge padding. This does not prove smaller tiles look bad, but small-tile execution is not proof of equivalent whole-face output.

## Fixed-tile conversion

Run `python -m tinysr.evaluation.deployment prepare --checkpoint CHECKPOINT --output work/deployment_bridge`. A directory picker asks for aligned square FFHQ images. `--images DIRECTORY` supplies it directly. The default uses 48 spread-out images, resizes each to the nominal 128-pixel training input, and extracts a 16-pixel patch at a deterministic location. Forty images calibrate quantization; eight different images check conversion. This is not a claim about generalization or a new training split.

The preparation tool validates and loads the actual EMA checkpoint, then writes its weights, calibration patches and PyTorch reference corrections into ignored `bridge.npz`, with technical metadata in `bridge.json`. The source dataset is read in place. It is not copied. No source paths are exported.

In an isolated environment with TensorFlow CPU 2.20.0 and this package installed, run `python -m tinysr.conversion.face --bridge work/deployment_bridge --output work/deployment_conversion`. This step needs no PyTorch installation. It transfers convolutions and skip connections, permutes PixelShuffle filters, verifies float parity, then writes FP32 and full-INT8 TFLite correction cores. It uses the pinned TensorFlow conversion path for reproducibility with the existing TFLite Micro deployment; migration to newer LiteRT quantization APIs is outside this change.

The exported model predicts normalized RGB corrections. Bicubic reconstruction remains outside the network, as in desktop inference. It is not a complete RGB-output replacement for the existing camera service. The service still accepts C16 only.

The converter rejects float parity errors above 0.0001, checks FP32 TFLite parity and rejects any floating tensor in the INT8 graph. INT32 biases and shape tensors are allowed. It reports actual operators and sizes; successful desktop conversion does not establish camera operator-version compatibility, arena fit or speed.

`local_only/sample_XXX/comparison.png` shows PyTorch FP32, TFLite FP32, TFLite INT8 and bicubic. These are isolated small patches, not complete face reconstructions. The reference means the original PyTorch prediction, not a high-resolution ground-truth photograph. Numerical errors measure conversion differences before final clipping. Use these images to assess quantization changes, not to claim a deployed model's image quality.

## Temporary camera benchmark

Close the viewer and IDE connection, then run `python -m tinysr.evaluation.deployment camera --output work/deployment_camera`. The tool finds the sole recognized OpenMV port and executes temporary MicroPython through the maintained USBDBG transport. It verifies the installed `/TinyFaceSR/models/c16-4x.tflite` against the local registry artifact before loading it with `load_to_fb=True`.

The probe runs one warmup and three measured calls using synthetic integer inputs. It reports model bytes, the firmware's reported tensor arena, Python heap snapshots, input fill time and prediction time. Prediction time includes firmware output conversion; it excludes between-repeat garbage collection, image preprocessing, bicubic enlargement, blending and saving. It does not measure end-to-end photo latency or image quality.

Firmware 4.5.9 converts neural outputs to floating-point arrays before calling a postprocessing callback. Returning `None` from the callback does not avoid that allocation. The report includes its derived output-copy size. Python heap counters are not total external-RAM counters, and the report deliberately leaves total peak RAM unknown.

The tool changes no camera files. It stops the resident application for the measurement. Unplug and reconnect afterward to restart the existing application. Keep `console_local.txt` for errors; send only `metrics_only.zip` with the numerical measurements.

A different installed integer model can be tested with `--model CAMERA_PATH --local-model LOCAL_TFLITE --timeout SECONDS`. The local file supplies the identity check. Model transfer and free-storage checks are separate, deliberate steps; the tool does not copy a large model onto a nearly full flash drive. Loading weights into the framebuffer does not move the tensor arena there in the inspected firmware.
