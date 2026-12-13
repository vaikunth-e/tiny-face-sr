# Enlargement memory and speed

These experiments measure the accepted split INT8 model and compare alternative execution methods. The deployed tiled model retains its original weights and arithmetic.

## Camera benchmarks

```sh
python -m tinysr.evaluation.execution_review prepare --review REVIEW --output PROFILES
python -m tinysr.evaluation.execution_review install --profiles PROFILES --root CAMERA_DRIVE
python -m tinysr.evaluation.execution_review measure --suite --review REVIEW --profiles PROFILES --output OUTPUT
```

Preparation extracts seven convolution probes, preserving all input channels and original quantization. Three probes use only the first 16 output filters. Installation verifies bytes and reserves 256 KiB of free space. Close viewer and IDE and reconnect after installation.

The default `measure` runs one enlargement prediction; `--suite` adds feature and isolated convolution measurements. Reports separate input filling, output delivery and callback conversion, and retain completed calls after communication failure. A subset of filters performs less work than the full layer. Timing does not establish which ARM kernel executed. Reconnect after measurement and share only `metrics_only.zip`.

## Alternative execution schedules

`native/stream_head.cpp` is a C++17 desktop reference that retains three rows per convolution stage. The derived row buffers total 585,728 bytes for a 128-pixel, 64-channel input, excluding weights, features, output and scratch space. Reference double-rounding matched synthetic TFLite reference kernels; optimized kernels differed by up to 13 integer levels in a stress case. This is not the deployed camera kernel.

The enlargement head has no intermediate nonlinear activations. `models/folded_head.py` combines its interior floating-point mapping into a 5×5 convolution and 8× PixelShuffle, retaining the original head at image boundaries. The interior requires 5.03 GMAC instead of 52.55 GMAC for the original head. Intermediate INT8 rounding prevents exact integer folding.

```sh
python -m tinysr.evaluation.execution_desktop --checkpoint CHECKPOINT --components REVIEW/components --output OUTPUT
```

Add `--native` with g++ or clang++ to compare the streaming reference. The command writes a research artifact, not a replacement camera model.

References: [StreamNet](https://proceedings.neurips.cc/paper_files/paper/2023/file/7526508f11bbe0a123af62b9dab1fbe1-Paper-Conference.pdf), [LiteRT quantization](https://developers.google.com/edge/litert/conversion/tensorflow/quantization/quantization_spec), [CMSIS-NN](https://arm-software.github.io/CMSIS-NN/latest/group__NNConv.html).
