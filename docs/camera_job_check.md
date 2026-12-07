# Camera execution check

Run `python -m tinysr.evaluation.camera_job_check features` from the repository root, with the viewer and IDE closed and a saved camera photo available. This uses the accepted components already installed from `work/split_int8_02`. It does not install models or replace camera boot files.

Default filename discovery reads `TinyFaceSR/photos` on the mounted drive identified by `.openmv_disk`, before opening the job connection. It does not require the resident application to answer. BMP files are preferred; names are sorted within that preference. Supply `--camera-root` to choose a drive, or `--photo` to choose a filename explicitly. Photo content is opened only by the camera during calculation.

The check keeps the shared device calculation, its 128-pixel input and its raw INT8 feature copy. It prepares an OpenMV logical channel while the camera is idle, verifies the job identity, and sends one start request. During calculation the host only receives camera events. Active SDK requests are forbidden until the camera announces completion. An observation timeout or lost USB connection closes the host connection without stop, resynchronization or restart commands.

Firmware is pinned to the observed 5.0.1 and the Python SDK to 1.0.9. CRC and sequence validation remain enabled. Per-frame ACKs are disabled for this diagnostic session: inspection of the tagged firmware found that it can request ACKs even when `send_event(wait_ack=False)` is used. This avoids making computation depend on a host acknowledgement. Normal application connections negotiate their own settings afterward.

The shared script records input filling, inference return, owned copying and model release separately. It checks that the owned feature bytes survive interpreter release. A feature pass requires all these steps, not just successful loading. Timings separate input filling from the interval to the output callback; that interval is not claimed to be pure kernel timing.

The camera also writes a small numeric journal under `TinyFaceSR/benchmarks/job-<id>.jsonl`. Do not browse or write the USB drive during a job. This record is independent of the live link. The user RGB LED is blue while waiting or working, green after completion, and red after a reported failure, if that firmware exposes the verified numeric LED API. A blue LED does not prove a hung camera is still progressing.

After a feature pass, run `python -m tinysr.evaluation.camera_job_check demo`. It requires a matching passed feature report from `work/camera_job_checks`. The camera performs all 64 enlargement regions and composition; the computer receives and saves the 1024-square result. This is a complete execution check using the existing calculation, not a replacement for the viewer or an automatic quality assessment. The default central 128-square crop can be changed with `--photo` and `--roi X Y SIDE`.

Each attempt keeps its own folder, an image-free `metrics_only.zip`, and any completed image locally. No image, image-derived digest, photo name or console text enters the metrics ZIP. Copy-survival digests are compared only in camera memory and are never exported.

If observation fails, wait for a terminal indication if possible, then cold-reset the camera before collecting its journal:

```
python -m tinysr.evaluation.camera_job_check collect --output <attempt-folder> --camera-root <mounted-camera-drive> --after-cold-reset
```

The collector preserves complete records before a torn final write. A saved final outcome can establish that calculation finished despite a lost link. It never turns that lost-link attempt into a live pass or unlocks the full demo. No saved final outcome means completion remains unknown; it is not proof of a specific crash.

Sources inspected: OpenMV `v5.0.1` `modules/py_protocol.c`, `protocol/omv_protocol.c`, and `lib/tflm/tflm_backend.cc`; its pinned MicroPython `ports/mimxrt/machine_led.c`; and installed `openmv` 1.0.9 `camera.py` and `transport.py`. Current documentation is useful background but does not override those source contracts. Hardware execution still needs verification on the connected camera.
