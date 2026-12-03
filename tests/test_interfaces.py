"""Public commands, scale reporting and shared sampler continuation"""

import json
import subprocess
import sys
import zipfile

import numpy as np
import pytest
from PIL import Image

from tinysr.camera.alignment import crop_from_rectangle
from tinysr.evaluation.reconstruction import compare, export_metrics


def test_help_does_not_import_optional_runtimes():
    # help must remain usable before camera and neural dependencies are installed
    program = """
import sys
from tinysr.cli import main
try:
    main(["--help"])
except SystemExit as error:
    assert error.code == 0
assert not {"torch", "cv2", "serial", "tensorflow"}.intersection(sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert "campaign" in result.stdout and "face-sr" in result.stdout
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("scale", [3, 8])
def test_reconstruction_export_reports_the_loaded_model_scale(tmp_path, scale):
    def predict(low):
        return np.zeros((low.height * scale, low.width * scale, 3), np.float32)

    predict.scale = scale
    _, metrics, _ = compare(
        Image.new("RGB", (128, 128), (100, 90, 80)),
        crop_from_rectangle((0, 0, 128, 128)),
        predict,
        reduction=2,
    )
    report = export_metrics(tmp_path, [{"sample": "sample_001", **metrics}])
    assert report["network_scale"] == scale
    assert report["samples"][0]["network_output_side"] == 64 * scale
    with zipfile.ZipFile(tmp_path / "metrics_only.zip") as archive:
        assert json.loads(archive.read("metrics.json"))["network_scale"] == scale
    with pytest.raises(ValueError, match="scale"):
        export_metrics(tmp_path, [metrics], network_scale=8 if scale == 3 else 3)


def test_sampler_continuation_matches_across_a_shuffle():
    from tinysr.training.state import BatchOrder

    uninterrupted = BatchOrder(7, 17)
    uninterrupted.next(3)
    resumed = BatchOrder(7, 17)
    resumed.load_state_dict(uninterrupted.state_dict())
    # cross the next shuffle so saving only the current order cannot pass
    assert [resumed.next(3) for _ in range(5)] == [
        uninterrupted.next(3) for _ in range(5)
    ]
