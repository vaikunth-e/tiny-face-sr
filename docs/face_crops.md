# Face detection and aligned photo upscaling

## Overview

Open a saved camera photograph and click **Detect faces**. The viewer draws orange rectangles and landmark dots. A landmark is an estimated eye, nose or mouth position. One detected face is selected automatically; with several faces, choose a numbered face from the list. The green rotated square shows the region proposed for processing. It may include some surrounding background.

Click **Face crop** to inspect the actual 64×64 image that C16 will receive. The software rotates and scales the crop using the eyes and mouth, preserving proportions. A crop crossing the photograph's edge uses reflected border pixels. This makes sampling possible; it does not recover anything outside the original photograph. Return to **Original** to inspect its location, or click **Aligned C16 4×** to process it. The application maps C16's correction back to the original location in a 1280×960 bicubic enlargement. **Save result** writes a separate PNG.

Manual selection remains available. On Original, drag a rectangle; that clears detector selections and creates an unrotated square enclosing the rectangle for aligned processing. **Face C16 4×** still uses the native-scale, manually selected rectangle and existing tiling. **Aligned C16 4×** instead normalizes the whole face to 64×64. **Bicubic 4×** supplies the common background/control. These are distinct comparison actions, and aligned processing is not claimed to be better yet.

This update uses the existing C16 weights. It adds no training or deeper network. Detection and aligned inference run on the desktop after opening a photo; the camera continues supplying ordinary live frames. No detection is added to `camera run` on the RT1062. A public sample and simulated input cannot establish detector reliability on real camera photographs. The existing viewer has a separately reported successful hardware check; that is evidence for the earlier preview and manual processing, not for these new features.

OpenCV is an optional dependency. Model acquisition is an explicit command that downloads a pinned 232,589-byte YuNet checkpoint. No photo is uploaded. Opening the viewer or clicking Detect never downloads weights automatically. Missing dependencies or weights produce an error explaining the prerequisite.

## Navigation

| Component | Responsibility | Explanation |
|---|---|---|
| `camera/faces.py` | Model download, verification and native-size detection | Implementation A |
| `camera/alignment.py` | Square crop, image sampling and reverse placement | Implementation B |
| `camera/photos.py` | Shared baseline loading and aligned inference API | Implementation C |
| `camera/viewer.py` and `cli.py` | Buttons, worker completion, selection and command routing | Implementation D |
| `tests/test_face_crops.py` | Coordinate, background and failure checks | Evidence |

## Installation and use

Apply `face-crops.patch` from its delivery ZIP using the accompanying PowerShell block. It targets the installed viewer including the connection feedback fix. It does not require the entire repository to match an old tree; Git checks the files changed by this patch. It does require that existing staged edits be committed or otherwise preserved first.

From the repository root in PowerShell, after applying the patch:

```powershell
& {
    .\.venv\Scripts\python.exe -m pip install -e ".[faces]"
    if ($LASTEXITCODE -ne 0) { throw "Face dependency installation failed." }

    .\.venv\Scripts\python.exe -m tinysr camera fetch-detector
    if ($LASTEXITCODE -ne 0) { throw "Detector download or verification failed." }

    .\.venv\Scripts\python.exe -m tinysr camera view
    if ($LASTEXITCODE -ne 0) { throw "Viewer stopped with an error." }
}
```

The first command uses the existing `.venv` interpreter's pip. `-e` makes the installed package refer to the checkout; `.` selects that checkout; `[faces]` requests `opencv-python-headless` in addition to the normal package dependencies. Pip may download wheels and adjust NumPy to satisfy dependency requirements. Headless OpenCV supplies detection and image transforms; Tk still draws the viewer. Existing camera/torch dependencies remain required for the respective functions and are not requested anew by this extra.

The second command follows `__main__` to `cli.main`, then the `camera fetch-detector` dispatch. Its default destination is `work/face_models/yunet.onnx`, relative to this working directory. The command prints that verified path, reuses a matching model, or fails on an unknown existing file. Optional `--output PATH` changes the download destination. If using that option, give the identical model path to `camera view --face-model PATH`; neither option selects a different detector architecture.

The third command opens the usual viewer without opening a camera until Connect is clicked. No camera is needed for Open photo, Detect faces, Face crop or still upscaling. The PowerShell block checks each native exit code and stops later commands on a failure; it does not uninstall successful dependency changes or delete a successfully downloaded model. Once the window is open, button errors are shown in dialogs, so a later successful window close is not evidence that every button action succeeded. There is no upload command in this workflow.

## Implementation A: detector model and face records

### `faces.cv_backend()`

This helper imports `cv2` only when face detection, crop preview or aligned processing is used. An absent module becomes a `RuntimeError` with the optional-extra installation command. This keeps serial preview and legacy bicubic/native C16 available without OpenCV. OpenCV's own loading/runtime errors propagate to the worker dialog rather than silently selecting a different detector.

### Model constants and `verify_detector(path)`

The source records an immutable OpenCV Zoo revision, an HTTPS model URL, exact byte count and SHA-256. `verify_detector` first requires a regular file, then compares both file length and the hash of all bytes. Missing files produce a fetch-command hint; a mismatch stops before OpenCV parses the checkpoint. This is a fixed model identity, not an automatic latest-version update. `DEFAULT_MODEL` is an ignored `work/` path, not a bundled weight file.

The chosen ONNX checkpoint is `face_detection_yunet_2023mar.onnx` from revision `f12e12798e8314f7c074a6656816c048dcc95b7a`, SHA-256 `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`. Model-source and license links appear under References.

### `fetch_detector(path)`

The CLI calls this function with its default or explicit output path. It creates parent directories, verifies an existing destination and returns it without network traffic if correct. For a missing destination it exclusively creates a neighboring `.onnx.part`; an existing partial blocks a second writer and is retained for inspection.

It reads at most the expected size plus one byte from the fixed URL with a 30-second network timeout. Any short or extra response is rejected. Only the expected-length data are written to the new partial. On a transfer exception or deliberate interruption, its owned stream is closed and partial removed. It then hashes the partial, opens the final destination exclusively, and copies the verified bytes. Exclusive creation refuses a destination created by another process. Failed final writes remove that newly created incomplete destination; `finally` removes the owned partial. This small download does not implement range resume. A process killed without Python cleanup can leave a partial, and a power failure is outside these exception-cleanup guarantees.

### `Face` and `detect_faces(source, model, threshold=0.8)`

`Face` is an immutable record containing an `(x,y,width,height)` rectangle, five `(x,y)` landmarks and confidence. Coordinates are in the opened photograph's pixels, not in the displayed canvas. The detector's five points are two eyes, nose and two mouth corners.

`detect_faces` validates the threshold in `(0,1]`, verifies the model, converts the Pillow input to RGB bytes and makes an explicit contiguous BGR copy for OpenCV. It creates `FaceDetectorYN` with the original image width/height; a 320×240 frame is not stretched into a square. The score threshold is 0.8, overlap-suppression threshold 0.3 and proposal limit 5,000. Overlap suppression removes redundant nearby detections of the same face. The model runs once on the opened photo and returns rows.

No rows becomes an empty tuple. Every present row must have 15 finite entries; invalid rows raise rather than becoming false no-face results. Nonpositive rectangles and rectangles wholly outside the image are skipped. Remaining rows become `Face` objects sorted by descending confidence. The function does not choose which person's face to process. Confidence is a model score, not a measured probability of correctness on camera images. Each button request creates its own detector; there is no live-video detector cache or tracking loop.

## Implementation B: preparation and reverse placement

### `FaceCrop` and its validation

A crop stores a center and a horizontal half-side vector, both measured in original photo pixels. The vector's length is half the square side; its direction permits rotation. The perpendicular vector is `(-axis_y, axis_x)`. Together they describe a square without changing the face's aspect ratio. Construction rejects nonfinite coordinates or a side shorter than two pixels. It stores a method label (`five_landmarks` or `manual_square`) but no photograph or path.

### `FaceCrop.corners()`

The function adds/subtracts the two half-side vectors from the center to produce top-left, top-right, bottom-right and bottom-left corners. They are floating source coordinates and can extend outside the photo. The viewer draws this polygon directly; it is not clamped into a distorted rectangle. Corners are geometric boundaries around pixel centers, which matters for the half-pixel arithmetic below.

### `crop_from_face(face)`

The viewer calls this after choosing a detection. It requires five finite points and sorts the two eye coordinates horizontally to keep a consistent left-to-right direction. It computes the eye midpoint, eye separation vector and vector from the eye midpoint to the mouth midpoint. Less than two pixels of eye or eye-to-mouth separation is rejected because orientation would be unstable.

The horizontal crop direction combines the eye line with a perpendicular to the eye-to-mouth vector. It normalizes that direction and sets its half-side length to the larger of twice eye separation and 1.8 times eye-to-mouth distance. The center is the eye midpoint shifted 0.1 of the way toward the mouth. This follows the framing rule used in FFHQ's alignment reference, but uses YuNet's five estimated landmarks rather than FFHQ's denser landmarks. It is therefore an approximation, not an assertion that two independent detectors reproduce identical training crops. The scale follows the measured face instead of a fixed 140-pixel region. Degenerate directions raise `ValueError` and prevent aligned inference.

### `crop_from_rectangle(roi)`

A manual drag supplies source `(x,y,width,height)`. Positive finite dimensions are required. The crop center is `(x+(w-1)/2, y+(h-1)/2)` and half-side length is `max(w,h)/2`; this encloses the rectangle in a square without stretching it. Its orientation is horizontal. It supplies manual correction without pretending that eyes or mouth were detected. A one-pixel rectangle can still be rejected by `FaceCrop`'s minimum side check.

### `FaceCrop.source_to_crop(size=64)`

This returns a 2×3 affine matrix: its first two columns rotate and scale source coordinates, and its final column translates the face center to the destination image center. An affine transform here means a position change, uniform scale and in-plane rotation; it does not synthesize a frontal head pose.

Each row is the corresponding half-side vector multiplied by `size/(2*axis_length_squared)`. The translation is `(size-1)/2` minus that matrix applied to the source center. The result maps square boundaries to `-0.5` and `size-0.5`, enclosing the destination's pixel centers. Using these half-pixel positions avoids a systematic half-pixel shift between crop preparation and the return to the full frame. A noninteger size or size below two raises.

### `FaceCrop.sample(source,size=64)`

This converts the photo to RGB and supplies the source-to-crop matrix to OpenCV `warpAffine`, with cubic interpolation and reflected border sampling. It returns a detached square Pillow image. Reflection supplies values where the square leaves the available photo; it must not be interpreted as newly observed scene content. At 64 this is exactly what the existing C16 predictor consumes. Resampling can blur a small face or remove detail from a large one; scale matching is an experiment, not a guarantee of a better input. This cubic resampling does not add a separate antialias prefilter for large reductions.

### `compose_aligned(source,crop,predict)`

The caller passes the original QVGA photo, explicit crop, and a function that predicts signed normalized RGB corrections. The function rejects non-QVGA input, samples a 64×64 canonical crop, and calls the predictor once. It requires a finite 256×256×3 result. This is a correction, not final RGB; a direct-RGB model would violate the interface.

For every predicted output pixel it calculates the minimum distance to a crop edge, then `alpha=clip(distance/16,0,1)`. Multiplying by alpha fades the correction over 16 pixels in the canonical 256×256 output. The fade width in the final photograph therefore scales with crop size; it is not a fixed 16 pixels there. Multiplying residual by 255 converts normalized corrections into the byte-valued background's units.

It obtains the crop matrix for size 256, inverts it to map canonical output coordinates back to source coordinates, then maps source pixel centers to the 4× output with `4*position+1.5`. Linear interpolation projects the correction onto a 1280×960 canvas; a constant zero border means no correction outside the transformed square. Finally it makes the *original full-frame* Pillow bicubic image, adds the projected correction, rounds using `floor(value+0.5)`, clips to 0–255 and returns RGB bytes as a Pillow image.

Only the correction is inverse-mapped. Pasting a full resampled crop would replace the background with pixels that went through an extra rotation/resizing cycle, even if the network predicted zero. Here zero prediction leaves the bicubic image byte-identical, which is asserted in tests. This provides a controlled comparison of C16 at different input scales, but does not establish correct reconstructed features or quantify quality without review.

## Implementation C: shared C16 inference

### `photos.load_c16(device)`

This extracts the former inline baseline loader into one function. It selects the registry entry `C16`, verifies its registered `best.pt` through `selected_artifact`, resolves `auto`/CPU/CUDA with `select_device`, and constructs `TorchResidual`. The existing loader insists on the baseline's exact width, depth, scale and residual semantics, loads tensors strictly and selects inference mode. It does not guess a new network from an arbitrary checkpoint. The same old weights are used by both comparison paths.

### `photos.upscale_photo(source,roi,device)`

The original function still requires 320×240, converts to RGB and returns a Pillow bicubic 1280×960 background when no ROI is supplied. With a manual ROI it calls `load_c16` and the existing native-scale compositor, which reads overlapping 64×64 source tiles, predicts 256×256 corrections and adds their valid interiors to the background. Its three-pixel context and 58-pixel valid step are retained. The update changes the loading location, not this behavior.

### `photos.upscale_aligned_photo(source,crop,device)`

This new API requires QVGA, loads C16 using the same helper and passes its `predict` method to `compose_aligned`. The unchanged predictor normalizes RGB bytes to [0,1], changes HWC to batched CHW for PyTorch, runs only the learned branch and returns signed HWC residuals. Errors propagate to the GUI worker. Each inference request loads its own baseline; no training state, model cache or result file is created automatically. A returned Pillow image remains in memory until explicitly saved.

## Implementation D: CLI and viewer

### CLI parse and dispatch

`cli.main` adds `camera fetch-detector --output` and `camera view --face-model`, both defaulting to the same ignored model path. Dispatch imports the downloader only for fetch, or passes the face-model path alongside the existing view options into `launch`. Other CLI paths, including the separately added identity training changes in another checkout, are not part of this patch. Applying it relies on Git's file/hunk checks, not overwriting the user's whole repository with this source tree.

### `viewer.launch` state and controls

The window minimum becomes 820×600 and gains a separate row for Detect faces, a readonly numbered face picker, Face crop and Aligned C16 4×. The status line moves below that row. New state contains the detection tuple, selected `FaceCrop` and optional prepared crop image. OpenCV remains lazy even though the small Python modules are imported. Existing preview, capture, serial discovery and native controls retain their code paths.

### `draw`, `show` and `redraw`

`draw` still fits the current image into the canvas. The new crop display permits up to 6× magnification instead of the ordinary 2× limit, using bilinear display interpolation; magnification does not change the 64×64 data passed to C16. In Original mode it maps source coordinates through the same display layout to paint orange detection rectangles, numbers and landmark dots. It then draws the selected crop as a green polygon. `show` and resize handler `redraw` now recognize `crop` mode in addition to original/result; the source and result remain available when switching views. Live capture still owns its independent latest-frame worker.

### `choose_photo`, selection handlers and `select_face`

Opening a new photograph clears prior detections, crop, prepared image, manual rectangle and result. Pressing the mouse on Original while idle clears detector state so a new manual drag cannot keep a stale landmark alignment. Motion still constructs the source rectangle; release calls `crop_from_rectangle`, stores the enclosing square and displays its outline. This uses source pixels regardless of canvas magnification.

`select_face` reads the numbered combobox index, validates it against the current detection tuple, derives a landmark crop and clears the manual native rectangle. A single detection is selected by the completion handler; several detections require an explicit choice. It reports the square side in source pixels and destination 64×64 size. Invalid landmarks clear aligned state and open an error dialog. Detection rectangles are not silently treated as native manual rectangles: the buttons expose different processing policies.

### `submit`, `detect` and `show_crop`

`submit(kind,function)` permits one photo task at a time, sets `busy`, disables the face picker and starts a daemon worker. That worker places `(kind,payload,error)` into the existing thread-safe queue. It never calls Tk directly. `detect` captures the current opened image, updates status and submits a detector call. It does not run on live frames. `show_crop` samples the selected crop on the GUI thread and switches the canvas to its actual canonical input; absent selection or dependency produces a clear status/dialog. Crop sampling is a small operation, not neural inference.

### `upscale` and `poll`

`upscale(neural,aligned=False)` preserves the old bicubic/native options. The aligned branch demands an explicit crop, captures source and crop into the request, and submits `upscale_aligned_photo`. The native C16 branch still demands a manual rectangle. Repeated clicks while busy return without creating another inference worker; opening a new source and dragging are also blocked during that request. Other viewing modes can still be selected.

`poll` retains serial-worker and benchmark handling, then consumes the typed photo queue. It clears busy and restores the face picker. Errors use a face-detection or upscale title according to kind. Detection success replaces the old detection set and clears the selected crop; one result is selected automatically, many prompt a choice, and none produces an explicit no-face message. No-face never triggers C16 or substitutes a fake detected box. Upscale success displays the returned full-frame image. `poll` schedules itself again after ten milliseconds; completion can switch the canvas back from Live to Original or Result. `close` retains the existing serial stop behavior; photo workers are daemon threads without a cancellation mechanism.

### Saved files and unchanged capture path

The existing Take photo writes the original displayed JPEG into the configured photo directory; it does not save these overlays. Save result exclusively writes the computed RGB image as PNG to the dialog's selected path; choosing an existing path fails. A PNG encoding failure can leave an incomplete file. Detection geometry, landmarks and crops are only held in memory in this first GUI workflow. No automatic photos, crop bundles or metrics ZIPs are written by detection; source photographs and final results remain local unless explicitly shared. The new modules form a reusable API for subsequent evaluation tools.

## Evidence, limitations and recovery

The full repository suite passed 85 tests with two optional skips (HAT descriptor and gdown-dependent checks). The existing synthetic perfect-match metric warning remains unrelated to face detection. Eight added tests cover square/rotated geometry, inverse coordinate mapping, translated/scaled landmarks, image-edge padding, exact background retention with zero residual, placed nonzero residuals, invalid outputs, no-face rows and acquisition failures. Download checks use deterministic fake bytes rather than claiming a network-service test.

Separately, actual pinned YuNet inference ran on a public astronaut sample embedded in a QVGA canvas. It returned one face. Real C16 CPU inference produced an aligned full-frame result. An actual Tk window was exercised with programmatic button callbacks for opening that sample, detection, automatic single-face selection, Face crop, Aligned C16, Save result and returning to Original. That establishes host execution, not physical camera detector accuracy or RT1062 resource fit. No new SR training or hardware inference was run.

If detection fails, retain the photo locally and report the exact dialog. Missing model: run fetch-detector. Wrong checkpoint hash: preserve the unexpected file elsewhere and fetch into a new destination; do not disable verification. A stale partial after a hard kill must be preserved or removed deliberately before rerunning fetch. If no face is found, manually draw the intended crop and inspect it; a score threshold is not proof that a region contains a face. If several faces are found, use the numbered list. If alignment is wrong, inspect the orange points and green square before interpreting any SR result.

For a first real-camera check, use saved QVGA photos with a nearby face, a smaller distant face, an off-center face, a tilted head and no face. Inspect whether the correct face is found, eyes/mouth are placed correctly, the square covers the intended face and its return position is right. Compare bicubic, manual native C16 and aligned C16 on the same photo at the same displayed size. This establishes whether crop preparation helps; a sharp output alone is not evidence of faithful features. Do not treat this small development check as a held-out accuracy benchmark.

The next network can reuse this preparation/placement interface, but its input size, output scale and residual interface must be explicit. A deeper model is not included. An on-camera detector still needs separate operator, memory and latency validation. The existing FOMO center-based device path remains separate until that work succeeds.

## Coverage index

| Executable change | Detailed explanation |
|---|---|
| `faces.py`: model constants, `cv_backend`, `fetch_detector`, `verify_detector`, `Face`, `detect_faces` | Implementation A |
| `alignment.py`: `FaceCrop` validation/corners/matrix/sample, `crop_from_face`, `crop_from_rectangle`, `compose_aligned` | Implementation B |
| `photos.py`: shared `load_c16`, native `upscale_photo`, new `upscale_aligned_photo` | Implementation C |
| `cli.main`: new parser arguments and dispatch | Implementation D, CLI |
| `viewer.launch`: layout/state; `draw`, `show`, `redraw`; `choose_photo`, selection, `select_face`; `submit` worker, `detect`, `show_crop`; `upscale`, `poll` | Implementation D |
| `pyproject.toml`: optional `faces` extra | Installation and use |
| New tests and executed GUI/public-sample checks | Evidence |

## References

- [OpenCV Zoo YuNet model and license](https://github.com/opencv/opencv_zoo/tree/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet)
- [FFHQ crop/alignment reference](https://github.com/NVlabs/ffhq-dataset/blob/master/download_ffhq.py), whose framing rule informs the five-landmark approximation
