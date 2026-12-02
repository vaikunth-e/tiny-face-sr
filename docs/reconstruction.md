# Photograph reconstruction comparison

## Overview

Open a photograph in the camera viewer, detect and select a face or draw a box, then click **Compare reconstruction**. Choose **Input reduction (per dimension)** from 1.25, 1.5, 2, 3, 4 or 8; the default is 2. On first use, a file chooser asks for the completed FaceSR `best.pt`. The confirmation shows the reference crop and reduced-input dimensions before processing. **8x checkpoint** changes the selected weights later.

The program extracts an unrotated square of original pixels. It trims its width down to a multiple of eight, reduces it by the selected level with bicubic interpolation, and reconstructs the reduced image with both bicubic and FaceSR. The result is a four-panel sheet: original crop, reduced input, bicubic reconstruction, model reconstruction. All panels use the same display size. Small panels are enlarged with nearest-neighbor interpolation for inspection; measurements always use original pixel dimensions.

Results go to the next unused `work/reconstruction/review_NNNN` folder. Individual PNGs and provenance stay in `local_only/sample_001`. `metrics_only.zip` contains anonymous numerical measurements, not images. The original photograph is preserved. The viewer's existing C16 buttons retain their prior behavior. This new comparison executes on the desktop, requires existing PyTorch and a completed FaceSR checkpoint, and does not train or deploy a model.

Crops must fit entirely inside the photo and have a trimmed width between 64 and 1024 pixels. A crop that crosses an edge is rejected; draw a smaller square. A manual rectangular selection is enclosed in a square, so selecting near an edge may still fail. No reflected padding or enlargement is used to manufacture reference pixels. Imported EXIF orientation is applied before selection.

A 140-pixel selected square becomes a 136-pixel reference and a 17-pixel model input. The architecture supports that shape, but training used 128-pixel inputs. Different facial scale and boundary effects can affect quality. This test measures recovery after deliberate reduction, not recovery of detail beyond the camera's original resolution. No real-time SR or embedded execution claim follows.

## API

`reference_crop(source, crop)` accepts a Pillow image and existing `FaceCrop`, returning original RGB pixels and the source rectangle. `compare(source, crop, predict, reduction=2)` returns named images, metrics and that rectangle. The predictor accepts an RGB Pillow image and returns a finite floating H×W×3 correction in normalized RGB units, with each dimension eight times the input.

`save_comparison(directory, source, crop, predict, identity, reduction=2)` creates a new private directory, saves PNGs/report, and returns the sheet and metrics. `run(photos, checkpoint, output, device, detector, roi, reduction=2)` evaluates an ordered list of paths with one loaded model. Without `roi`, each photograph must have exactly one detected face; use the viewer for multiple faces. An explicit rectangle applies to every photo in that batch. `export_metrics(output, rows, reduction=2)` writes the anonymous summary archive.

The CLI is `python -m tinysr face-sr reconstruct --photos PHOTO [PHOTO ...] --checkpoint BEST --output NEW_OUTPUT`, with optional `--reduction` (default 2), `--device`, `--detector`, and `--roi X Y WIDTH HEIGHT`. Paths with spaces must be quoted. Run from the repository root. The output directory must not exist. The process returns a nonzero status if any photograph fails, but preserves successful cases and failure records. Local `source.txt` files map numbered samples back to input paths. Raw error messages are private. Model-load failures stop the whole run before per-photo processing; use a new output directory when retrying.

## Interpretation

L1 is mean absolute RGB error after dividing bytes by 255. PSNR is `-10*log10(mean squared normalized RGB error)`. These measurements cover the entire crop. Exact matches have `exact_match: true` and `psnr_rgb: null` rather than a nonstandard JSON infinity. Compare bicubic and model on the same crop; these scores are not directly interchangeable with earlier central-region FFHQ measurements.

The comparison is a development diagnostic. Keep a fixed photo set and examine all cases, including failures. Neither execution success nor a sharper appearance automatically establishes better reconstruction. Detection on the original photograph isolates reconstruction; it does not establish detection performance on the reduced input.

## Completed crop diagnostic

The preceding six-face FFHQ comparison found a mean pixel-square advantage of approximately 0.20 dB over alignment, with six wins and six losses across twelve placements. Excluding one face reduced the advantage to approximately 0.035 dB. All exact-insertion controls matched direct inference. Those findings support keeping the diagnostic and controls, not changing live alignment globally or expanding geometry variants indefinitely.

## Reduction levels and fixed network scale

| Selected reduction | Input from 256-square reference | Raw network output | Scored output |
|---|---:|---:|---:|
| 1.25 | 205 | 1640 | 256 |
| 1.5 | 171 | 1368 | 256 |
| 2 (default) | 128 | 1024 | 256 |
| 3 | 85 | 680 | 256 |
| 4 | 64 | 512 | 256 |
| 8 (legacy) | 32 | 256 | 256 |

The input width is rounded with `floor(reference_width/reduction+0.5)`. Both methods receive the same reduced pixels. Bicubic enlarges directly to the reference. FaceSR still enlarges eightfold; its byte RGB output is then reduced to the reference with Pillow Lanczos, unless it already matches. That final resizing is part of the evaluated method and can affect sharpness and error. It is not a newly trained 2× model. Raw intermediate network images are not saved, avoiding duplicate large images. Lower degradation can require more memory because the network input and intermediate output are larger.

Reports use `tinysr.reconstruction.v2`: `network_scale` remains 8, while `requested_reduction`, `actual_reduction`, `network_output_side` and `output_resampling` describe the actual experiment. Existing v1 archives retain their original meanings. Comparing levels requires the same photograph and crop; do not redraw the selection between levels. The viewer retains the level during the session and captures its value when processing starts, so a later selector change does not alter an in-flight run.
