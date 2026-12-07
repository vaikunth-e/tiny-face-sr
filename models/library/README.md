# Model library

Place selected desktop FaceSR inference checkpoints (`.pt` files) here and commit them with the code. The viewer lists their filenames in the **SR model** drop-down at startup. Restart the viewer after adding files.

Use inference checkpoints such as `best.pt`, `best_l1.pt` or `latest.pt`, rather than optimizer/resume files such as `last.pt`.

Use descriptive filenames, for example `facesr-8x-reconstruction-v1.pt` or `facesr-3x-gan-v1.pt`. Renaming a file does not change its model. The existing C16 buttons continue to use their bundled baseline.

INT8 FaceSR exports (`.tflite`) also appear in **SR model**. Keep each export with its adjacent JSON description, using the same filename stem. The description records the model's scale, RGB correction format, and file checksum. Both photo comparison buttons run the selected export on the desktop CPU. The exported weights keep their saved integer scales and zero points.

Install a desktop interpreter with `python -m pip install "ai-edge-litert==2.4.1"`. The viewer can then use INT8 exports alongside its PyTorch checkpoints. INT8 desktop timing depends on the CPU runtime and does not establish camera speed or memory use.
