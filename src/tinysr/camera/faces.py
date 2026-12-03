"""Verified desktop face detection with explicit model acquisition"""

from dataclasses import dataclass
from pathlib import Path
import urllib.request

import numpy as np

from tinysr.common.io import sha256

DEFAULT_MODEL = Path("work/face_models/yunet.onnx")
MODEL_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
    "f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)
MODEL_BYTES = 232589
MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def cv_backend():
    """Import OpenCV only when detection or aligned processing is requested"""
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError(
            'Install face tools with python -m pip install -e ".[faces]"'
        ) from error
    return cv2


def fetch_detector(path=DEFAULT_MODEL):
    """Download the pinned small model without replacing an unknown local file"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        verify_detector(path)
        return path
    partial = path.with_suffix(path.suffix + ".part")
    # exclusive creation prevents two writers sharing a partial download
    with partial.open("xb") as stream:
        try:
            with urllib.request.urlopen(MODEL_URL, timeout=30) as response:
                data = response.read(MODEL_BYTES + 1)
            if len(data) != MODEL_BYTES:
                raise ValueError(
                    "Detector download length differs from the pinned model"
                )
            stream.write(data)
        except BaseException:
            stream.close()
            partial.unlink(missing_ok=True)
            raise
    try:
        verify_detector(partial)
        # a competing destination is never overwritten
        with path.open("xb") as stream:
            try:
                stream.write(partial.read_bytes())
            except BaseException:
                stream.close()
                path.unlink(missing_ok=True)
                raise
    finally:
        partial.unlink(missing_ok=True)
    return path


def verify_detector(path):
    """Require the exact reviewed YuNet bytes before OpenCV loads them"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("Run python -m tinysr camera fetch-detector first")
    if path.stat().st_size != MODEL_BYTES or sha256(path) != MODEL_SHA256:
        raise ValueError("Detector model differs from the pinned YuNet checkpoint")


@dataclass(frozen=True)
class Face:
    """One source-pixel rectangle and five landmarks from YuNet"""

    box: tuple[float, float, float, float]
    landmarks: tuple[tuple[float, float], ...]
    confidence: float


def detect_faces(source, model=DEFAULT_MODEL, *, threshold=0.8):
    """Return score-ordered detections without selecting a face for the operator"""
    if not 0 < threshold <= 1:
        raise ValueError("Detection threshold must be in (0, 1]")
    verify_detector(model)
    cv2 = cv_backend()
    rgb = np.asarray(source.convert("RGB"), dtype=np.uint8)
    height, width = rgb.shape[:2]
    # preserve native proportions instead of stretching QVGA into a square
    detector = cv2.FaceDetectorYN.create(
        str(model), "", (width, height), threshold, 0.3, 5000
    )
    _, rows = detector.detect(rgb[:, :, ::-1].copy())
    found = []
    for row in rows if rows is not None else ():
        if len(row) != 15 or not np.isfinite(row).all():
            raise ValueError("Detector returned invalid face geometry")
        x, y, w, h = map(float, row[:4])
        if w <= 0 or h <= 0 or x + w <= 0 or y + h <= 0 or x >= width or y >= height:
            continue
        landmarks = tuple(tuple(map(float, p)) for p in row[4:14].reshape(5, 2))
        found.append(Face((x, y, w, h), landmarks, float(row[14])))
    return tuple(sorted(found, key=lambda face: face.confidence, reverse=True))
