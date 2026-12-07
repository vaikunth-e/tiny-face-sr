# Run the accepted split model from ROM

The feature extractor has completed physical camera inference, but copying its 1 MiB output failed. Its measured arena was 5,268,560 bytes and its weights were 1,296,448 bytes. Loading those weights from ROM should avoid their RAM copy. This is an expected saving, not a new hardware measurement. Neither inference speed nor the separate USB failure is fixed by this change.

The model bytes, quantization, input size, tile schedule and image composition stay unchanged. Both the diagnostic and existing viewer use the same device program. ROM loading is explicit: missing files, mismatched hashes or files without the mapping interface cause a failure. There is no automatic fallback that could disguise the memory result.

## Prepare and install

1. Close the viewer. Leave the microSD card out so the installed internal-flash app and saved photos remain the boot/data source.
2. Run `python -m tinysr.evaluation.rom_storage prepare` from the repository. This verifies the completed dataset comparison and copies its exact two model components into `work/camera_rom` on the computer. It does not open USB or write to the camera.
3. In OpenMV IDE, connect the camera and choose **Tools → ROM File System → Edit ROMFS on OpenMV Cam**. Before editing, use **Commit → save to a .img file** to keep a computer backup of the existing ROMFS. Reopen the camera ROMFS editor if needed.
4. Add the two `.tflite` files from `work/camera_rom` to the ROMFS root. Preserve their names and all existing ROMFS files. Check the editor's capacity display. Commit the edited ROMFS to the camera. Do not use Reset ROMFS, erase the filesystem or change firmware. If the editor or capacity is unavailable, stop and report that result.
5. Close the IDE and unplug/reconnect the camera. The model files now belong at `/rom/split-<model>-features.tflite` and `/rom/split-<model>-enlargement.tflite`. ROM is read-only during normal operation; copying files to the USB drive does not install them there.

## Check and use

Run `python -m tinysr.evaluation.camera_job_check features --model-storage rom`. The camera checks each model's hash and verifies that its file exposes the buffer interface used by the 5.0.1 loader for direct flash access. A pass requires real inference, a retained 1 MiB feature copy, survival after releasing the feature model and a completed live USB observation. A constructor check alone is insufficient.

After that passes, run `python -m tinysr.evaluation.camera_job_check demo --model-storage rom`. It finds the matching ROM feature proof, completes all 64 regions and saves the received image in its new computer-only run folder. The result must also be inspected visually. No output photo is saved on the camera.

To select ROM in the existing viewer, run `python -m tinysr.evaluation.rom_storage enable`, then launch `python -m tinysr camera view`. The choice is stored under ignored `work/`, bound to the exact model hashes. The viewer keeps its current controls and transport; this setting does not repair its separate long-job USB problem. Use `python -m tinysr.evaluation.rom_storage filesystem` to restore the previous loading choice. The original camera model files and boot app are retained throughout.

If USB observation is lost, do not restart immediately: native inference may still be running. The previous physical feature prediction took approximately 82 seconds after input filling. LED color is not reliable on the measured firmware. Allow the job to finish, then cold-reset and collect the journal with the existing Collect action. A recovered completed calculation is separate evidence from a successful live image transfer.

## Validation and limits

Host tests cover unchanged export bytes, refusal to overwrite different files, ROM buffer-interface checks in the actual device program, both component loads, cache survival, composition, model-bound selection and proof isolation between ROM and ordinary files. Device calculations in those tests are simulated. Physical ROM installation, memory savings, full output and USB stability still require the camera run.

Sources: [OpenMV model loading](https://docs.openmv.io/v5.0.1/openmvcam/tutorial/ml/ml-module/loading-a-model.html), [ROMFS editor](https://docs.openmv.io/v5.0.0/openmvcam/tutorial/tools/ide/romfs.html), and [the tagged 5.0.1 loader](https://github.com/openmv/openmv/blob/v5.0.1/modules/py_ml.c).
