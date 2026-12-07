# Camera-owned tiled GAN demonstration

This demonstration uses the accepted residual C64/B16 8x GAN's existing verified INT8 split files. It calculates the feature tensor once, owns a 1 MiB signed-integer cache, releases that interpreter, then runs the original 64 overlapping enlargement regions. The original quantization and shifted boundary schedule remain unchanged. Each RGB correction is added to a bicubic background on the camera. No result or intermediate file is written to camera flash.

The default measurement is a memory check, not a photograph demonstration. It uses synthetic input, retains the complete feature cache, allocates a 1024x1024 RGB565 framebuffer and predicts one enlargement region. This checks the important simultaneous allocations. It refuses floating-point callbacks. Passing this does not establish all 64 calls are stable, image quality, or whole-application peak RAM.

The run action captures one QVGA frame, takes the square beginning at x=96/y=56 with side 128, and makes a 1024x1024 face image. There is no face detector or automatic tracking in this first standalone demonstration. Place a face inside that centered square, or supply --roi X Y SIDE. A different side is bicubically resized to 128. --photo NAME instead reads that existing file inside TinyFaceSR/photos; it does not read a host photograph. This is a face-only result, not a full-frame face/background composite.

The final RGB565 framebuffer is published through Image.flush and downloaded through the existing USBDBG get_jpeg path used for camera viewing. The PC writes result.jpg. Neither the neural calculation nor the bicubic background is performed by the PC. The transmitted viewing image is JPEG and the camera compositor uses RGB565 and OpenMV bicubic interpolation, so final pixels need not equal the desktop RGB/PIL renderer. Raw model schedule agreement does not remove these representation differences. JPEG encoding quality is controlled by firmware preview settings; no lossless-output claim is made.

The temporary program retains the completed framebuffer until the host downloads it and stops the program. The host validates transfer dimensions/JPEG through the maintained transport. Output and console stay in a new ignored work/tiled_demo_NN folder. The allowlisted metrics_only.zip contains only the numerical device report. Never share result.jpg or console_local.txt if they contain private camera material.

## Firmware and preparation

The documented OpenMV 5.0.1 ml.Model callback supplies raw native output tensors. The old 4.5.9 wrapper observed in the physical benchmark automatically returns float32 and failed allocating its feature copy. This tool requires firmware 5.0.1 or newer and also checks actual signed one-byte output at runtime. No internal native-parent API or custom firmware is used.

Before changing firmware, close the viewer and IDE and run the package Backup.ps1. It verifies local copies of camera main.py and TinyFaceSR, including photos/models/configuration. These are private local backups, not metrics to upload. Use OpenMV IDE's firmware-update workflow for the detected RT1062 and select a release providing the documented API. Keep filesystem erasure disabled when offered. The package does not flash firmware or overwrite camera boot files. Updating firmware can change resident-app compatibility; preview/service behavior must be retested afterward. Retain the previous firmware as a rollback option.

After reconnecting and closing the IDE, run the package runner with -Action Check. It requires the already installed two benchmark components and the passed work/split_int8_02 review. If firmware flashing erased the model files, reinstall the verified split components using the existing split-camera Install command before running this tool. Do not recreate or recalibrate the models.

Only after Check completes should Run be used. This invokes all 64 tiles and downloads the result automatically. Progress reports identify feature extraction and completed tiles. Several minutes of neural time plus Python composition are expected; only device measurements can establish total time. Existing reports and results are not overwritten. A failure keeps partial PC status and console and stops the temporary program. Reconnect afterward before using the resident application.

This is a command-line demonstration using the existing execution and transfer code. The viewer is closed during it; GUI initiation and automatic face detection remain subsequent integration work. No optimized native scheduling, folding or new training is introduced.

Sources: [raw callback contract](https://docs.openmv.io/v5.0.1/library/omv.ml.html), [Image.flush](https://docs.openmv.io/v5.0.1/library/omv.image.Image.html), [firmware updates](https://docs.openmv.io/dev/openmvcam/tutorial/tools/ide/firmware.html).
