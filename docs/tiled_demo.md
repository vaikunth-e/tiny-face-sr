# Standalone tiled GAN demonstration

This command runs the same camera calculation as the [viewer](tiled_viewer.md), with the viewer and IDE closed. It extracts features once, retains a 1 MiB INT8 cache and runs 64 enlargement regions. The camera composes a 1024×1024 RGB565 result and transfers it to the computer.

Use OpenMV firmware 5.0.1 or newer and the [verified split components](split_inference.md). Back up `main.py`, `TinyFaceSR/` and ROMFS before updating firmware. Preserve camera storage when flashing.

```sh
python -m tinysr.evaluation.tiled_demo check --output work/tiled_check
python -m tinysr.evaluation.tiled_demo run --output work/tiled_run
```

`check` uses synthetic input, retains the feature cache, allocates the output framebuffer and runs one enlargement region. `load-check` stops after loading the feature model. `run` executes the complete image. Use `--roi X Y SIDE` to change the default centered 128-square crop or `--photo NAME` to use a saved camera photograph. `--review` selects the verified component review.

The output is a face-only image. The camera publishes it through `Image.flush`; the host saves the received image and numeric report in the selected output folder. The temporary program does not write result images to camera storage. Reconnect after execution to restore the resident app. Keep photographs and console files local; share only `metrics_only.zip`.

References: [raw callbacks](https://docs.openmv.io/v5.0.1/library/omv.ml.html), [Image.flush](https://docs.openmv.io/v5.0.1/library/omv.image.Image.html).
