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

All comparison sheets have the same left-to-right order: bicubic, model, HR. View them at 100% zoom or zoom into the same coordinates. Image viewers that fit the entire sheet to the screen can hide improvements. Scores use the central 960-square region of the original insert, excluding 32 HR pixels at each artificial boundary, for both direct and pipeline results. Gray background is excluded so its easy pixels cannot dominate the score. These scores therefore differ from the trainer's full-square validation scores.

Detection must find exactly one face. No face, multiple faces or degenerate landmark geometry produces an explicit partial result and diagnostic instead of silently choosing a face or claiming successful restoration. Other runtime failures stop the command and can leave partial output. Use a new output directory after addressing the error; there is no append/resume behavior.

## Interpretation

This is a clean synthetic control, not a camera simulation of sensor noise, optics, exposure or JPEG processing. Center and offset share the same source pixels and HR truth; only placement changes. Alignment can still resample or change framing. Use the saved model input and crop outline to investigate that difference before attributing all changes to the network.

The command loads the completed model once with strict checkpoint matching and inference mode. It reuses `FaceSR`, `detect_faces`, `crop_from_face`, `FaceCrop.sample` and `compose_aligned`; it does not replace the live viewer or change its selected model. The trainer, shared training engine and architecture files are untouched, preserving their resume identities.

Keep output under ignored `work/`. The ZIP deliberately contains FFHQ-derived images and is not an image-free metrics export. It does not archive arbitrary output files, original filesystem paths, checkpoints, private context, host information or camera photographs. Data/checkpoint files are read only. A crash before ZIP completion can leave an incomplete archive: share it only after the completion message.
