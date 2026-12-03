"""Original-pixel crop geometry and scores shared by photograph reviews"""

import numpy as np
from PIL import Image, ImageOps

from tinysr.camera.alignment import pixel_aligned_crop


def load_photo(path):
    """Apply orientation metadata once and release the source file before inference"""
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def reference_crop(source, crop, *, multiple=8):
    """Extract original pixels without rotation, enlargement or invented borders"""
    square = pixel_aligned_crop(crop)
    side = int(square.axis[0] * 2)
    left = int(round(square.center[0] - (side - 1) / 2))
    top = int(round(square.center[1] - (side - 1) / 2))
    if not isinstance(multiple, int) or multiple < 1:
        raise ValueError("Crop multiple must be a positive integer")
    # legacy comparisons retain 8-pixel alignment; full-output review needs none
    extent = side // multiple * multiple
    left += (side - extent) // 2
    top += (side - extent) // 2
    if not 64 <= extent <= 1024:
        raise ValueError("Select a square between 64 and 1024 source pixels wide")
    if (
        left < 0
        or top < 0
        or left + extent > source.width
        or top + extent > source.height
    ):
        raise ValueError(
            "Crop extends outside the photo; draw a smaller square inside the image"
        )
    box = (left, top, left + extent, top + extent)
    return source.convert("RGB").crop(box), box


def scores(image, reference):
    """Measure the entire matched crop in RGB units normalized to zero through one"""
    error = (
        np.asarray(image, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    ) / 255
    mse = float(np.mean(error**2))
    return {
        "l1": float(np.mean(abs(error))),
        "psnr_rgb": float(-10 * np.log10(mse)) if mse else None,
        "exact_match": mse == 0,
    }
