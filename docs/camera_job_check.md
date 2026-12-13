# Camera execution check

Close the viewer and IDE. Install the verified `work/split_int8_02` components and keep a saved camera photo available. Use firmware 5.0.1 and openmv SDK 1.0.9 for the diagnostic.

```sh
python -m tinysr.evaluation.camera_job_check features
python -m tinysr.evaluation.camera_job_check demo
```

The first command verifies inference and that the 1 MiB owned feature cache survives interpreter release. The second requires a matching passed feature report and executes all 64 enlargement regions, composes the 1024-square image and saves it on the computer. Add `--model-storage rom` to both for ROM loading. Use `--camera-root`, `--photo` or `--roi X Y SIDE` to select storage, photo or crop. The default finds BMP files on the `.openmv_disk` drive.

During calculation the host receives events without sending active requests. The diagnostic disables frame ACKs but retains CRC and sequence checks. On connection loss it closes without issuing a stop or restart. The camera writes a numeric journal under `TinyFaceSR/benchmarks/job-<id>.jsonl`. Do not browse the mounted drive during inference.

After a lost connection, allow computation to finish, cold-reset, then collect:

```sh
python -m tinysr.evaluation.camera_job_check collect --output ATTEMPT_FOLDER --camera-root CAMERA_DRIVE --after-cold-reset
```

A completed journal establishes device calculation, not successful live transfer. Reports under `work/camera_job_checks` separate input filling, inference, copying and release. `metrics_only.zip` excludes photographs, names, image digests and console text.
