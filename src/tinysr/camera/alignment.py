"""Inspectable square face geometry and inverse-mapped neural corrections"""

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .faces import cv_backend


@dataclass(frozen=True)
class FaceCrop:
    """Source-pixel center and horizontal half-side vector of a rotated square"""

    center: tuple[float, float]
    axis: tuple[float, float]
    method: str

    def __post_init__(self):
        if (
            not np.isfinite((*self.center, *self.axis)).all()
            or np.hypot(*self.axis) < 1
        ):
            raise ValueError(
                "Face crop must have finite coordinates and side at least two pixels"
            )

    def corners(self):
        """Return source coordinates in top-left, top-right, bottom-right order"""
        center, x = np.asarray(self.center), np.asarray(self.axis)
        y = np.array([-x[1], x[0]])
        return np.array(
            [center - x - y, center + x - y, center + x + y, center - x + y]
        )

    def source_to_crop(self, size=64):
        """Map source pixel centers into a square image with the chosen sample count"""
        if type(size) is not int or size < 2:
            raise ValueError("Crop sample count must be an integer of at least two")
        x = np.asarray(self.axis, dtype=np.float64)
        y = np.array([-x[1], x[0]])
        linear = np.stack((x, y)) * (size / (2 * np.dot(x, x)))
        # pixel centers use a half-pixel offset at both image boundaries
        offset = np.array([(size - 1) / 2] * 2) - linear @ self.center
        return np.column_stack((linear, offset))

    def sample(self, source, size=64):
        """Decode a square RGB crop, reflecting pixels when it crosses the frame"""
        cv2 = cv_backend()
        pixels = np.asarray(source.convert("RGB"))
        crop = cv2.warpAffine(
            pixels,
            self.source_to_crop(size),
            (size, size),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        return Image.fromarray(crop)


def crop_from_face(face):
    """Approximate FFHQ framing from five detector landmarks rather than a fixed box"""
    points = np.asarray(face.landmarks, dtype=np.float64)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        raise ValueError("Expected five finite face landmarks")
    eyes = sorted(points[:2], key=lambda point: point[0])
    eye_vector = eyes[1] - eyes[0]
    eye_mid = (eyes[0] + eyes[1]) / 2
    mouth_mid = (points[3] + points[4]) / 2
    downward = mouth_mid - eye_mid
    if np.linalg.norm(eye_vector) < 2 or np.linalg.norm(downward) < 2:
        raise ValueError("Face landmarks are too small or degenerate for alignment")
    # follow FFHQ's eye/mouth framing rule using YuNet's five-point estimates
    axis = eye_vector + np.array([downward[1], -downward[0]])
    length = np.linalg.norm(axis)
    if length < 1e-6:
        raise ValueError("Cannot determine face orientation")
    axis *= max(np.linalg.norm(eye_vector) * 2, np.linalg.norm(downward) * 1.8) / length
    return FaceCrop(tuple(eye_mid + downward * 0.1), tuple(axis), "five_landmarks")


def crop_from_rectangle(roi):
    """Enclose a manually selected rectangle in an unrotated square"""
    x, y, w, h = map(float, roi)
    if not np.isfinite((x, y, w, h)).all() or min(w, h) <= 0:
        raise ValueError("Manual face rectangle must have positive finite dimensions")
    return FaceCrop(
        (x + (w - 1) / 2, y + (h - 1) / 2), (max(w, h) / 2, 0), "manual_square"
    )


def pixel_aligned_crop(crop):
    """Keep estimated center/side while snapping an unrotated square to pixel edges"""
    side = max(2, int(np.floor(2 * np.hypot(*crop.axis) + 0.5)))
    # integer boundaries require an integer or half-integer pixel-center midpoint
    left, top = np.floor(np.asarray(crop.center) - (side - 1) / 2 + 0.5).astype(int)
    return FaceCrop(
        (float(left + (side - 1) / 2), float(top + (side - 1) / 2)),
        (side / 2, 0.0),
        "pixel_square",
    )


def compose_aligned(source, crop, predict, *, size=64, scale=4):
    """Warp only a learned 64-to-256 correction onto an unchanged bicubic background"""
    cv2 = cv_backend()
    if source.size != (320, 240):
        raise ValueError("Aligned camera upscaling requires a 320×240 photo")
    if size < 2 or scale not in (4, 8):
        raise ValueError("Unsupported aligned model dimensions")
    extent = size * scale
    canonical = crop.sample(source, size)
    residual = np.asarray(predict(canonical), dtype=np.float32)
    if residual.shape != (extent, extent, 3) or not np.isfinite(residual).all():
        raise ValueError("Expected a finite 256×256×3 normalized correction")
    # taper the correction before projection so the square has no hard seam
    y, x = np.ogrid[:extent, :extent]
    distance = np.minimum(np.minimum(x, extent - 1 - x), np.minimum(y, extent - 1 - y))
    alpha = np.clip(distance / 16, 0, 1).astype(np.float32)
    matrix = crop.source_to_crop(extent)
    # compose inverse crop mapping with the full-frame 4x pixel-center mapping
    inverse = cv2.invertAffineTransform(matrix)
    inverse[:, :2] *= scale
    inverse[:, 2] = inverse[:, 2] * scale + (scale - 1) / 2
    correction = cv2.warpAffine(
        residual * alpha[..., None] * 255,
        inverse,
        (320 * scale, 240 * scale),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    base = np.asarray(
        source.convert("RGB").resize(
            (320 * scale, 240 * scale), Image.Resampling.BICUBIC
        )
    )
    output = np.clip(
        np.floor(base.astype(np.float32) + correction + 0.5), 0, 255
    ).astype(np.uint8)
    return Image.fromarray(output)
