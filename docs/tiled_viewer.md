# Tiled GAN in the camera viewer

Use OpenMV firmware 5.0.1 or newer with raw signed INT8 callbacks. Install the resident [camera application](camera_service.md) and the verified [split model](split_inference.md). [ROM storage](rom_models.md) describes direct flash loading. The viewer reads the accepted review from `work/split_int8_02` and checks the model files before starting inference.

Run `python -m tinysr camera view`. Capture or open a camera photo, draw a face rectangle, choose **Small GAN 8× (camera)** and click **Upscale face**. The viewer encloses the rectangle in a square within the photograph; the camera resizes it to 128×128 and produces a 1024×1024 face image. It does not paste the face into an enlarged background.

The camera extracts features, retains a 1 MiB INT8 cache, releases the feature interpreter and processes 64 overlapping enlargement regions. It adds the corrections to bicubic RGB on the camera. The computer receives the result; it does not run neural inference.

Preview pauses during processing. The worker switches from the resident connection to the official OpenMV SDK, reports progress and restores the resident application after the job. Disconnect and window closure request cancellation; a blocking prediction must return first. Reconnect after a failed restoration.

The viewer saves decoded output pixels under `work/camera_gan_results/run_NNNN/result.png`. **Computer results** lists these images. Camera RGB565 composition and JPEG transfer differ from desktop RGB rendering. No GAN result or intermediate file is written to camera flash.

The standalone [demo](tiled_demo.md) and [job check](camera_job_check.md) use the same device calculation. Load-only checks do not measure inference or transfer.
