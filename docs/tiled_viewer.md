# Use the camera viewer for tiled GAN upscaling

Launch the existing camera viewer with `python -m tinysr camera view`. Take a photo or open a saved camera photo. Draw the face rectangle with the existing Select face control, choose Small GAN 8× (camera) in Model, then click Upscale face. The rectangle is enclosed in a square and shifted inside the original photograph. A square that cannot fit is refused rather than silently cutting it smaller. The highlighted square shows the actual crop passed to the camera. That crop is resized to 128 square and enlarged to a 1024 square face result; it is not pasted into a full-frame background in this demonstration.

The viewer retains its current layout, automatic connection, preview, capture, camera-file browser and Original/Result buttons. C16 remains a separate model choice using the unchanged resident-app command. The GAN calculation takes over the camera temporarily, so preview pauses while it runs. Status text shows feature extraction and tile progress. The Tk thread remains available; Disconnect or closing the window requests cancellation. A blocking device prediction or USB read may delay completion of cancellation.

The serial worker closes the resident protocol connection before opening the official OpenMV protocol connection for the existing tiled demo. All normalization, feature extraction, 64 enlargement regions and RGB composition execute on the camera. The host only supplies the selected photo name/crop and decodes/displays the returned JPEG. There is no desktop SR fallback. The implementation uses the same verified INT8 split components and original shifted tile schedule; it does not train or convert a model.

After the job, the worker restarts the installed camera main.py without changing it, closes the debug connection without stopping that restarted program, and reconnects the resident client. This restoration is attempted after success, failure and cancellation. If the camera cannot reconnect, the existing error dialog and disconnected state are used. A physical USB/firmware compatibility failure may still require unplugging and reconnecting. No success is inferred from a restart request alone: the resident hello must also succeed before the viewer continues.

The received pixels are saved as PNG under a fresh work/camera_gan_results/run_NNNN/result.png on the computer. It appears automatically under Result. Open photo now contains Camera photos, Camera results and Computer results tabs; the last lists locally saved GAN images. Camera flash receives no GAN result or intermediate file. The camera still retains an INT8 feature cache and RGB565 output framebuffer in RAM. JPEG preview encoding, RGB565 and OpenMV interpolation differ from desktop RGB/PIL, so final-image equality is not claimed.

The raw INT8 prerequisite remains OpenMV firmware 5.0.1 or newer, with actual signed one-byte callbacks checked by the execution code. The existing work/split_int8_02 review and its two installed benchmark models are required. Missing local review files produce an error before the resident app is interrupted. Back up camera main.py and TinyFaceSR before changing firmware, using the previously supplied Backup.ps1. Firmware update and resident-app compatibility checks remain physical steps; this viewer patch does not flash firmware, replace boot files, or install models. C16 behavior after a firmware change needs retesting independently.

This integration retains manual face selection. Automatic on-camera detection is still a separate unresolved deployment task; it has not been silently replaced by a desktop detector. The desktop backend remains available through its existing command-line argument. No training/identity code, model weights or Unity jobs are changed.

Validation separates simulated worker/transport recovery, selected-crop routing, local result browsing and existing numerical tests from physical execution. The supplied source archive is the patch baseline. Model assets excluded from that archive were used from the previously recovered public baseline for local checks. Full Tk tests require an actual display; skips are reported rather than counted as executed UI checks.


## Official protocol correction

The physical camera was confirmed as firmware 5.0.1 with protocol 1.0.2 and bootloader 1.0.3 using openmv 1.0.9. The legacy fixed-size USBDBG version request returned no bytes. The GAN path now delegates negotiation, version, script execution, console and stream handling to that official SDK; legacy USBDBG remains separate for old diagnostic tools. The standalone tiled-demo command uses the same new adapter.

The SDK decodes the transmitted frame to RGB888. The host saves those decoded pixels as PNG rather than introducing another JPEG encoding. This does not undo camera-side JPEG compression. The Computer results tab recognizes both new PNGs and previous JPEGs. The model and tile calculations are unchanged.

Execution, stop, restart and resident-reconnection errors are preserved together rather than replacing the first error with a recovery error. Physical script execution, final-frame transfer and app restoration still require testing; successful version negotiation alone does not establish those operations.

## Mounted camera files

The GAN script locates TinyFaceSR using the same mount order as the resident app:
`/sdcard`, `/sd`, `/flash`, then the older root layout. It uses that one folder
for the selected photo and both verified model components. On firmware 5.0.1,
the USB drive's TinyFaceSR folder is normally `/flash/TinyFaceSR` inside Python.
The host's drive letter has no role in the temporary camera script.

Failure reports distinguish locating the app, loading, converting and cropping
the photo. They include a numeric errno when available. Detailed tracebacks stay
in the local console file. The initial resident hello can skip bounded startup
console text while waiting for its own reply; transaction IDs, protocol, byte
counts and payload checksums are still checked. Other commands remain strict.

## Feature-model allocation

The owned 1 MiB feature copy is allocated in the raw-output callback, after the
feature model has loaded and produced its output. It is retained while the
feature interpreter is released. The script does not reserve this copy during
the loader's temporary arena planning. Checksum file objects and buffers leave
scope before garbage collection and model loading.

The report records heap counters before and after each model load, around the
feature copy, after the feature model is released and after cleanup. Successful
loads also report model-file and tensor-arena sizes. Heap counters include
GC-owned model allocations; adding the arena to those counters would count that
memory twice. These snapshots do not measure the largest contiguous free block
or the full pipeline's peak memory. A physical run must establish whether both
model loading and the later owned copy fit.

The temporary GAN program passes pixel coordinates as `(x, y)` pairs to
`get_pixel` and `set_pixel`, matching the firmware 5.0.1 implementation. Reads
request `rgbtuple=True` explicitly so normalization and composition receive
three color channels. Tests require this argument format for both input pixels
and output composition.

## Shared startup check

Load-only checks and full viewer jobs now use the same device program, imports,
heap instrumentation and model-loading path. The `load_only` setting controls
only whether execution stops after the feature model loads. A load-only success
does not establish feature prediction, the owned copy, enlargement or transfer.
The `load-check` action in `tinysr.evaluation.tiled_demo` uses this shared path.

Both modes print bounded `micropython.mem_info()` summaries before and after
model construction, including on failure. The host keeps these summaries in the
image-free report. On the RT1062's 32-bit MicroPython build, the printed max-free
counts are 16-byte GC blocks; the report includes that unit and a byte value.
The ROM query records its actual error message if the runtime API differs, so
an unsuccessful query is never treated as verified ROM capacity. No ROM erase
or write operation is performed.
