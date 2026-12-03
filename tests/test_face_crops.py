"""Check crop geometry, preserved backgrounds and detector acquisition boundaries"""

from dataclasses import replace
from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from tinysr.camera.alignment import (
    FaceCrop,
    compose_aligned,
    crop_from_face,
    crop_from_rectangle,
)
from tinysr.camera.faces import Face, detect_faces, fetch_detector


@pytest.fixture
def face():
    return Face(
        (80, 40, 100, 120),
        ((100, 70), (140, 80), (122, 95), (106, 114), (132, 119)),
        0.95,
    )


def test_face_geometry_is_square_and_transform_invertible(face):
    crop = crop_from_face(face)
    corners = crop.corners()
    edges = np.roll(corners, -1, axis=0) - corners
    assert np.allclose(np.linalg.norm(edges, axis=1), np.linalg.norm(edges[0]))
    assert abs(np.dot(edges[0], edges[1])) < 1e-7
    # the canonical boundaries bracket pixel centers at -0.5 and 63.5
    mapped = np.column_stack((corners, np.ones(4))) @ crop.source_to_crop().T
    assert np.allclose(mapped, [[-0.5, -0.5], [63.5, -0.5], [63.5, 63.5], [-0.5, 63.5]])
    assert crop.axis[1] != 0


@pytest.mark.parametrize(
    "center,axis", [((15, 10), (30, 8)), ((160, 120), (40, -12)), ((315, 230), (35, 0))]
)
def test_zero_correction_cannot_change_background(center, axis):
    pytest.importorskip("cv2")
    pixels = np.random.default_rng(7).integers(0, 256, (240, 320, 3), dtype=np.uint8)
    source = Image.fromarray(pixels)
    crop = FaceCrop(center, axis, "test")
    result = compose_aligned(source, crop, lambda image: np.zeros((256, 256, 3)))
    assert np.array_equal(
        np.asarray(result),
        np.asarray(source.resize((1280, 960), Image.Resampling.BICUBIC)),
    )
    assert crop.sample(source).size == (64, 64)


def test_manual_crop_projects_correction_to_original_location():
    pytest.importorskip("cv2")
    source = Image.new("RGB", (320, 240), (100, 100, 100))
    crop = crop_from_rectangle((100, 60, 40, 40))
    result = np.asarray(
        compose_aligned(source, crop, lambda _: np.full((256, 256, 3), 0.1))
    )
    assert np.all(result[320, 480] == 126)
    assert np.all(result[:235] == 100) and np.all(result[405:] == 100)
    assert np.all(result[:, :395] == 100) and np.all(result[:, 565:] == 100)
    with pytest.raises(ValueError, match="finite"):
        compose_aligned(source, crop, lambda _: np.full((256, 256, 3), np.nan))


def test_landmark_translation_and_scale_preserve_crop_relationships(face):
    old = crop_from_face(face)
    moved = replace(
        face, landmarks=tuple((2 * x + 20, 2 * y - 10) for x, y in face.landmarks)
    )
    new = crop_from_face(moved)
    assert np.allclose(new.center, np.asarray(old.center) * 2 + [20, -10])
    assert np.allclose(new.axis, np.asarray(old.axis) * 2)
    with pytest.raises(ValueError, match="degenerate"):
        crop_from_face(replace(face, landmarks=((10, 10),) * 5))
    with pytest.raises(ValueError):
        crop_from_rectangle((0, 0, 0, 20))


def test_detector_acquisition_retains_unknown_and_validates_partial(
    monkeypatch, tmp_path
):
    from tinysr.camera import faces
    import hashlib

    data = b"model fixture"
    monkeypatch.setattr(faces, "MODEL_BYTES", len(data))
    monkeypatch.setattr(faces, "MODEL_SHA256", hashlib.sha256(data).hexdigest())
    calls = []

    def download(*args, **kwargs):
        calls.append(True)
        return BytesIO(data)

    monkeypatch.setattr(faces.urllib.request, "urlopen", download)
    path = tmp_path / "model.onnx"
    assert fetch_detector(path).read_bytes() == data
    fetch_detector(path)
    assert len(calls) == 1
    path.write_bytes(b"unknown")
    with pytest.raises(ValueError, match="pinned"):
        fetch_detector(path)
    assert path.read_bytes() == b"unknown"
    path.unlink()
    monkeypatch.setattr(
        faces.urllib.request, "urlopen", lambda *a, **k: BytesIO(b"bad")
    )
    with pytest.raises(ValueError, match="length"):
        fetch_detector(path)
    assert not path.exists() and not path.with_suffix(".onnx.part").exists()


def test_detector_result_validation_and_no_face(monkeypatch, tmp_path):
    from tinysr.camera import faces

    monkeypatch.setattr(faces, "verify_detector", lambda _: None)
    rows = None

    class Detector:
        def detect(self, rgb):
            assert rgb.shape == (240, 320, 3)
            return None, rows

    class Factory:
        @staticmethod
        def create(*args):
            assert args[2] == (320, 240)
            return Detector()

    monkeypatch.setattr(
        faces, "cv_backend", lambda: type("CV", (), {"FaceDetectorYN": Factory})
    )
    source = Image.new("RGB", (320, 240))
    assert detect_faces(source) == ()
    rows = np.array([[30, 40, 50, 60, 35, 45, 55, 45, 45, 60, 35, 80, 55, 80, 0.95]])
    found = detect_faces(source)
    assert len(found) == 1 and found[0].box == (30, 40, 50, 60)
    rows[0, 2] = np.nan
    with pytest.raises(ValueError, match="geometry"):
        detect_faces(source)
