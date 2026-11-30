# Offline face-pipeline review

The `face-sr offline` command reads validation originals from an existing `face-sr prepare` dataset. It compares clean bicubic reduction through the trained network directly and through the desktop face detector, landmark alignment and inverse placement. No camera connection or training is involved.

For each selected original, it makes a 128-square observation and embeds it in a QVGA frame, centered and offset. A matching HR reference contains the native 1024-square original at exactly eight times the insert coordinates. It does not stretch the original to QVGA or manufacture an HR reference by upscaling LR pixels.

Run from the repository root after installing face dependencies and acquiring the pinned detector:

```powershell
python -m pip install -e ".[faces]"
python -m tinysr camera fetch-detector
$data = Read-Host "Path to the prepared face_sr_data directory"
$checkpoint = Read-Host "Path to the completed best.pt checkpoint"
python -m tinysr face-sr offline --data $data --checkpoint $checkpoint --output work/ffhq_pipeline_review --count 6 --device auto
```

Use the existing environment's Python. The final command selects six validation rows in ascending numeric ID order; it never uses training or test rows. Use `--count 1` for a smaller first run. `--detector` can explicitly name the pinned detector at another location. The output directory must be new.

## Read the output

- `sample_NNN_direct_sheet.png`: bicubic, direct model and original HR, at native pixel scale
- `sample_NNN_center_pipeline_sheet.png` and `sample_NNN_offset_pipeline_sheet.png`: the same original insert region after whole-frame bicubic, the face pipeline and native HR reference
- `*_input.png`: clean synthetic QVGA frame; `*_direct_input.png`: original clean LR square
- `*_detection.png`: numbered yellow boxes, red landmarks, cyan aligned crop outline
- `*_model_input.png`: the exact aligned 128-square crop delivered to the network
- `*_bicubic.png`, `*_model.png`, `*_reference.png`: individual full-frame images at 2560x1920
- `metrics.json`: selected FFHQ IDs, checkpoint identity, detection outcomes and reconstruction scores
- `ffhq_review.zip`: allowlisted sheets, input diagnostics and metrics for sharing; individual full-frame outputs stay outside this ZIP to reduce duplication

The original direct and pipeline sheets have the same left-to-right order: bicubic, model, HR. View them at 100% zoom or zoom into the same coordinates. Image viewers that fit the entire sheet to the screen can hide improvements. Scores use the central 960-square region of the original insert, excluding 32 HR pixels at each artificial boundary, for both direct and pipeline results. Gray background is excluded so its easy pixels cannot dominate the score. These scores therefore differ from the trainer's full-square validation scores.

Detection must find exactly one face. No face, multiple faces or degenerate landmark geometry produces an explicit partial result and diagnostic instead of silently choosing a face or claiming successful restoration. Other runtime failures stop the command and can leave partial output. Use a new output directory after addressing the error; there is no append/resume behavior.

## Interpretation

This is a clean synthetic control, not a camera simulation of sensor noise, optics, exposure or JPEG processing. Center and offset share the same source pixels and HR truth; only placement changes. Alignment can still resample or change framing. Use the saved model input and crop outline to investigate that difference before attributing all changes to the network.

The command loads the completed model once with strict checkpoint matching and inference mode. It reuses `FaceSR`, `detect_faces`, `crop_from_face`, `FaceCrop.sample` and `compose_aligned`; it does not replace the live viewer or change its selected model. The trainer, shared training engine and architecture files are untouched, preserving their resume identities.

Keep output under ignored `work/`. The ZIP deliberately contains FFHQ-derived images and is not an image-free metrics export. It does not archive arbitrary output files, original filesystem paths, checkpoints, private context, host information or camera photographs. Data/checkpoint files are read only. A crash before ZIP completion can leave an incomplete archive: share it only after the completion message.

## Compare crop geometry with frozen weights

Add `--crop-comparison` to the existing command and use a new output directory. The same selected validation rows, two placements, detector, checkpoint, OpenCV cubic sampler, border behavior, correction fading and inverse compositor are used in every arm. Detection occurs once per placement and its result is shared. This evaluates crop preparation, not a newly trained model or a changed viewer default.

```powershell
python -m tinysr face-sr offline --data $data --checkpoint $checkpoint --output work/ffhq_crop_comparison --count 6 --device auto --crop-comparison
```

The three modes are:

- `aligned`: the original landmark-based square, including its estimated rotation and fractional position
- `pixel`: the same estimated center and side length, rounded to an integer-sided, unrotated square whose boundaries follow source pixel edges
- `known_insert`: the exact 128-square synthetic insert, using its known position; this is a reference control, not a method available for arbitrary camera photos

`pixel_aligned_crop` rounds side length to the nearest pixel, with a minimum of two. It sets left/top by rounding `center - (side-1)/2` to integers, then reconstructs the source pixel-center midpoint. Consequently each center coordinate moves by at most half a pixel, side length changes by at most half a pixel unless the minimum applies, and rotation becomes zero. It does not use the synthetic insert's coordinates to construct the pixel arm. Crops crossing the frame still use the existing reflection behavior; they are not clamped into another framing.

Input sampling is the same single affine operation as before. When side is 128, the pixel arm reads an exact unrotated 128-square patch. Otherwise the sampler still resizes it to 128. Projection back into the final image also remains necessary. This is a geometry comparison, not a test of a different resizing kernel or a guarantee of avoiding all interpolation.

New shared outputs:

- `*_crop_sheet.png`: landmark aligned, pixel-aligned square, original HR, left to right
- `*_pixel_model_input.png`: exact pixel-arm network input
- `*_known_insert_model_input.png`: exact known-insert control input
- `*_detection.png`: cyan landmark square and magenta pixel square on the same detection

Individual `*_pixel_model.png` and `*_known_insert_model.png` full frames stay local, outside the shareable ZIP. Existing direct sheets, pipeline sheets and inputs remain available. The expanded ZIP is still called `ffhq_review.zip` inside the new output directory.

Comparison reports use schema `tinysr.offline_faces.v2`. Existing top-level per-position model scores still describe `aligned`; the added `modes` object contains all three modes. Each includes the original central-960 scores plus `model_face_core` scores on the central 512-square region. `bicubic_face_core` supplies the matching smaller-region baseline. The smaller region checks whether a difference is present around the face rather than arising only from the insert's outer region. It is a fixed central region, not a semantic skin/face segmentation.

The known-insert output is compared pixel by pixel with direct inference inside the central 960 region. A maximum difference of at most one byte-valued RGB level sets `control_passed=true`. More than one sets report status `control_failed` and prints a warning. This prevents a coordinate or unit problem from being mistaken for a quality difference. Detection failures still yield `partial`; neither complete processing nor passing this numerical control establishes visual improvement.

Compare both overall and face-core scores and inspect matching skin, eye, hair and glasses regions. These FFHQ images already have standardized orientation, favoring an unrotated crop. A pixel-arm win here would justify considering it for camera testing, not deleting support for rotated faces or claiming general camera superiority.

### Evidence motivating the comparison

The initial six-image clean-input diagnostic used the selected epoch-54 model. Mean L1 was 0.020035 for bicubic, 0.017037 for direct inference, 0.018603 for centered alignment and 0.018545 for offset alignment. Thus the complete pipeline retained about half the direct model's measured error reduction on that subset. All twelve detections succeeded. A separate exact-box composition check using precomputed direct corrections reproduced the scored direct-output pixels. These observations motivate isolating crop geometry; they do not establish a pixel-arm win, camera performance, or a universal detector failure rate.
