# Model library

Place selected desktop FaceSR inference checkpoints (`.pt` files) here and commit them with the code. The viewer lists their filenames in the **SR model** drop-down at startup. Restart the viewer after adding files.

Use inference checkpoints such as `best.pt`, `best_l1.pt` or `latest.pt`, rather than optimizer/resume files such as `last.pt`.

Use descriptive filenames, for example `facesr-8x-reconstruction-v1.pt` or `facesr-3x-gan-v1.pt`. Renaming a file does not change its model. The existing C16 buttons continue to use their bundled baseline.
