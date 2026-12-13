# Split INT8 inference

The residual C64/B16 8× model is split before its first enlargement convolution. Both components retain the trained weights, operator versions and quantization parameters. Feature extraction runs once on a 128×128 input. The enlargement component reads overlapping 20-pixel feature windows with two context pixels per side and keeps their centers. Windows shift inward at image boundaries to preserve the original padding.

## Verify and export

```sh
python -m pip install -e ".[camera,test]"
python -m pip install "ai-edge-litert==2.4.1"
python -m tinysr.evaluation.split_review --synthetic --output work/split_synthetic
python -m tinysr.evaluation.split_review --images FFHQ_DIRECTORY --count 2 --output work/split_int8_02
```

The dataset review compares whole and tiled INT8 corrections and rendered RGB for direct 128→1024 enlargement and restoration from 128, 85 and 64 pixels to 256. Integer disagreement fails the review. `--model` selects another residual export with its matching JSON description. Use a new output directory.

The review writes `components/features.tflite`, `components/enlargement.tflite`, `components/split.json`, `report.json`, `metrics_only.zip` and local comparison images. Timings are desktop measurements.

## Install and measure

Close the viewer and IDE. The installer requires a passed dataset review and verifies hashes and free space. It preserves boot files and photos, backing up the old identical benchmark before removing it when space requires.

```sh
python -m tinysr.evaluation.split_camera install --review work/split_int8_02 --root CAMERA_DRIVE_ROOT
```

Reconnect the camera, then run:

```sh
python -m tinysr.evaluation.split_camera measure --review work/split_int8_02 --output work/split_camera_01
```

The files reside in `TinyFaceSR/benchmarks/`. The benchmark measures one prediction per component, model bytes, arena size, heap and callback type. It does not compose a photograph. For direct flash loading and complete image execution, see [ROM storage](rom_models.md) and [the tiled viewer](tiled_viewer.md).
