# Split INT8 inference

This check retains the trained residual 8x generator and changes how its enlargement layers execute. It cuts the existing TFLite graph before the first enlargement convolution. It preserves constant weights, operator versions and quantization parameters. It does not train or recalibrate a model.

The feature extractor processes the entire input once. The enlargement component reads overlapping regions of the resulting INT8 features and retains the centers. Two extra feature pixels on each side provide the enlargement convolutions with their original neighbors. At image boundaries, the region shifts inward so the graph retains its original outer padding.

The desktop implementation is an execution comparison. It keeps the feature extractor and enlargement interpreters in memory simultaneously. It also runs the original whole model as a reference, which can require substantial desktop RAM. It does not demonstrate the camera's complete peak memory or speed.

## Run the comparison

Install the existing project and the desktop runtime if they are not installed:

```powershell
python -m pip install -e ".[camera,test]"
python -m pip install "ai-edge-litert==2.4.1"
```

The default input is the library's residual C64/B16 GAN INT8 model and its matching JSON description. To use another residual 8x export, supply `--model` and keep its description next to it.

An engineering check uses synthetic images and contains no face-quality assessment:

```powershell
python -m tinysr.evaluation.split_review --synthetic --output work/split_synthetic
```

For a dataset comparison, replace `FFHQ_DIRECTORY` with the original square 1024-pixel FFHQ PNG directory:

```powershell
python -m tinysr.evaluation.split_review --images FFHQ_DIRECTORY --count 2 --output work/split_faces
```

Two selected faces produce eight cases. Each face gets a 128-to-1024 enlargement and three restoration comparisons. The restoration reference is 256 pixels, reduced to 128, 85 or 64 pixels before model execution. The model still produces an 8x native output. The restoration comparison downsamples that result to 256 pixels.

Each case prints progress and compares the original and split integer corrections, including outer edges and internal region joins. It also compares the rendered RGB pixels. Any integer disagreement fails the review and must be investigated before deployment.

The output contains:

- `components/features.tflite` and `components/enlargement.tflite`, with fixed 128-pixel feature extraction and a 20-pixel enlargement window by default
- `components/split.json`, binding their identities, integer units and individual array sizes
- `report.json` and image-free `metrics_only.zip`, containing parity measurements and explicitly desktop timing
- `local_only/`, containing the native input, reference, both native 8x results, restored comparisons and comparison sheets for dataset tests

Dataset files are read in place. Existing output folders are preserved. Use a new output folder for a repeat.

## What comes next

After the trained export passes this check, measure component arena allocations and the complete photo pipeline on the physical camera. The two fixed component files alone are not an installation of camera photo SR. Detection, bicubic reconstruction, image storage, firmware output conversions and interpreter lifetimes still contribute to the camera's memory and execution time.

## Measure the components on the camera

Close the viewer and OpenMV IDE first. The benchmark temporarily stops the resident app. Installation requires the OPENMV drive root and a passed dataset comparison with all four cases for at least two faces.

```powershell
python -m tinysr.evaluation.split_camera install --review work/split_int8_02 --root CAMERA_DRIVE_ROOT
```

The installer verifies both component files against the passed review. If space is insufficient, it backs up the identical old small-GAN benchmark under ignored `work/split_camera_backups/`, verifies that copy, and removes only that old benchmark from the camera. A different model is never removed. Boot files, resident models and photos are retained. The two new files go under `TinyFaceSR/benchmarks/`.

Unplug and reconnect the camera after installation, then run:

```powershell
python -m tinysr.evaluation.split_camera measure --review work/split_int8_02 --output work/split_camera_01
```

The temporary device program verifies each file again, loads one component at a time and makes one synthetic-input prediction per component. It records file size, firmware-reported tensor arena, Python heap snapshots, callback output representation, and physical timing. If feature extraction fails, the enlargement component is still checked. Progress appears every 15 seconds while waiting for a slow prediction.

The result is an image-free `metrics_only.zip`; the full console stays local. A four-byte callback output reveals floating-point output conversion even when the model itself is INT8. A one-byte output indicates the raw integer callback path. This check does not retain the full feature cache, compose a final RGB image, run face detection or measure the complete pipeline's peak RAM. Those allocations must be tested in the subsequent integration.
