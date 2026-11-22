"""Desktop upscaling of a saved QVGA frame using the maintained 4× pipeline"""

from PIL import Image

from .capture import QVGA


def upscale_photo(source, roi=None, *, device="auto"):
    """Return 4× RGB with optional C16 enhancement inside a source-coordinate ROI"""
    if source.size != QVGA:
        raise ValueError("4× camera upscaling requires a 320×240 source photo")
    source = source.convert("RGB")
    baseline = source.resize((1280, 960), Image.Resampling.BICUBIC)
    if roi is None:
        return baseline

    from tinysr.common.device import select_device
    from tinysr.evaluation.compose import compose
    from tinysr.models.registry import model_records, selected_artifact
    from tinysr.models.runtime import TorchResidual

    record = next(item for item in model_records() if item["id"] == "C16")
    model = TorchResidual(
        selected_artifact(record, "best.pt"), record["channels"], select_device(device)
    )
    return compose(source, baseline, roi, model.predict)[0]
