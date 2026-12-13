# Load the split model from ROM

ROM loading maps the verified model files directly from flash instead of copying their weights into RAM. The feature model uses 1,296,448 file bytes; its measured arena was 5,268,560 bytes. The feature cache occupies 1 MiB. ROM loading preserves the model and tile schedule.

## Install

1. Close the viewer. Keep the installed app and photos on their existing boot/data storage; leave the SD card out for the internal-flash setup.
2. Run `python -m tinysr.evaluation.rom_storage prepare`. This copies the verified split files to `work/camera_rom`.
3. In OpenMV IDE, open **Tools → ROM File System → Edit ROMFS on OpenMV Cam**. Save a backup `.img` through **Commit**.
4. Add both `.tflite` files to the ROMFS root, preserving names and existing files. Check capacity and commit. Do not reset ROMFS or erase the filesystem.
5. Close IDE and reconnect the board. The files appear under `/rom/`.

## Verify and use

```sh
python -m tinysr.evaluation.camera_job_check features --model-storage rom
python -m tinysr.evaluation.camera_job_check demo --model-storage rom
python -m tinysr.evaluation.rom_storage enable
python -m tinysr camera view
```

The checks verify file hashes, the loader's buffer interface, feature-cache survival and complete output. The viewer selection is stored in `work/` and bound to model hashes. `python -m tinysr.evaluation.rom_storage filesystem` restores ordinary file loading. Missing or incompatible files cause errors rather than fallback. See [job recovery](camera_job_check.md) for a lost connection.

Reference: [OpenMV ROMFS](https://docs.openmv.io/v5.0.0/openmvcam/tutorial/tools/ide/romfs.html), [model loading](https://docs.openmv.io/v5.0.1/openmvcam/tutorial/ml/ml-module/loading-a-model.html).
