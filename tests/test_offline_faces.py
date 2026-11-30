"""Check matched references, split isolation and the actual compositor path"""
import json
import zipfile

import numpy as np
from PIL import Image
import pytest

from tinysr.common.io import sha256
from tinysr.evaluation import offline_faces as review


def test_reference_uses_original_pixels_at_eight_times_the_frame_offset():
    pixels = np.random.default_rng(2).integers(0, 256, (1024, 1024, 3), dtype=np.uint8)
    original = Image.fromarray(pixels)
    for position in review.POSITIONS.values():
        low, frame, truth = review.frame_pair(original, position)
        x, y = position
        assert frame.size == (320, 240)
        assert truth.size == (2560, 1920)
        assert np.array_equal(np.asarray(frame.crop((x, y, x + 128, y + 128))), np.asarray(low))
        assert np.array_equal(np.asarray(truth.crop((x * 8, y * 8, (x + 128) * 8, (y + 128) * 8))), pixels)
    with pytest.raises(ValueError):
        review.frame_pair(original, (200, 0))


def bundle(tmp_path):
    data = tmp_path / 'data'
    data.mkdir()
    pixels = np.random.default_rng(1).integers(0, 256, (1024, 1024, 3), dtype=np.uint8)
    path = data / '00001.png'
    Image.fromarray(pixels).save(path)
    row = {'id': 1, 'split': 'val', 'path': path.name, 'sha256': sha256(path)}
    (data / 'pairs.json').write_text(json.dumps({'schema': 'tinysr.face_pairs.v1', 'rows': [row]}))
    return data, row


def test_split_hash_and_path_guards(tmp_path):
    data, row = bundle(tmp_path)
    assert review.select_rows(data, 1) == [row]
    for changed, match in [({**row, 'split': 'train'}, 'Not enough'),
                           ({**row, 'path': '../outside.png'}, 'inside'),
                           ({**row, 'sha256': 'changed'}, 'changed')]:
        (data / 'pairs.json').write_text(json.dumps({'schema': 'tinysr.face_pairs.v1', 'rows': [changed]}))
        with pytest.raises(ValueError, match=match):
            review.select_rows(data, 1)


def test_zero_correction_actual_pipeline_and_allowlisted_export(tmp_path, monkeypatch):
    pytest.importorskip('cv2')
    from tinysr.camera.faces import Face
    import tinysr.camera.faces as faces
    data, _ = bundle(tmp_path)
    monkeypatch.setattr(faces, 'verify_detector', lambda _: None)
    calls = []
    def predict(image):
        calls.append(image.size)
        (output / 'unrelated_private.txt').write_text('must stay local')
        return np.zeros((1024, 1024, 3), dtype=np.float32)
    monkeypatch.setattr(review, 'load_predictor', lambda *_: (predict, {'checkpoint_epoch': 57}))
    # fixed landmarks exercise the actual sampler and inverse compositor
    face = Face((110, 70, 80, 100), ((135, 100), (175, 100), (155, 125), (140, 145), (170, 145)), 0.99)
    monkeypatch.setattr(review, 'detect_faces', lambda *_: [face])
    output = tmp_path / 'review'
    review.run(data, 'unused.pt', output, count=1)
    result = json.loads((output / 'metrics.json').read_text())
    assert result['status'] == 'complete'
    assert len(calls) == 3 and set(calls) == {(128, 128)}
    for position in review.POSITIONS:
        base = Image.open(output / f'sample_001_{position}_bicubic.png')
        model = Image.open(output / f'sample_001_{position}_model.png')
        assert np.array_equal(np.asarray(base), np.asarray(model))
    with zipfile.ZipFile(output / 'ffhq_review.zip') as z:
        assert 'metrics.json' in z.namelist()
        assert 'unrelated_private.txt' not in z.namelist()
        assert not any(n.endswith(('_bicubic.png', '_model.png', '_reference.png')) for n in z.namelist())
        assert all(n == 'metrics.json' or n.endswith('.png') for n in z.namelist())
        assert all('/' not in n for n in z.namelist())
    with pytest.raises(FileExistsError):
        review.run(data, 'unused.pt', output, count=1)


@pytest.mark.parametrize('kind', ['no_face', 'multiple_faces', 'invalid_geometry'])
def test_detector_failure_is_not_a_success(tmp_path, monkeypatch, kind):
    import tinysr.camera.faces as faces
    data, _ = bundle(tmp_path)
    monkeypatch.setattr(faces, 'verify_detector', lambda _: None)
    monkeypatch.setattr(review, 'load_predictor', lambda *_: (lambda _: np.zeros((1024,1024,3)), {}))
    from tinysr.camera.faces import Face
    bad = Face((10,10,50,50), ((20,20),) * 5, 0.99)
    found = {'no_face': [], 'multiple_faces': [bad, bad], 'invalid_geometry': [bad]}[kind]
    monkeypatch.setattr(review, 'detect_faces', lambda *_: found)
    output = tmp_path / 'review'
    review.run(data, 'unused.pt', output, count=1)
    result = json.loads((output / 'metrics.json').read_text())
    assert result['status'] == 'partial'
    assert all(r['status'] == kind for r in result['samples'][0]['positions'].values())
    assert not list(output.glob('*_pipeline_sheet.png'))


def test_existing_model_checkpoint_adapter(tmp_path):
    torch = pytest.importorskip('torch')
    from tinysr.models.face_sr import FaceSR
    torch.set_num_threads(1)
    model = FaceSR(4, 1)
    path = tmp_path / 'model.pt'
    torch.save({'model_config': {'channels': 4, 'blocks': 1, 'input_size': 128},
                'model_state': model.state_dict(), 'epoch': 57}, path)
    predict, identity = review.load_predictor(path, 'cpu')
    result = predict(Image.new('RGB', (128,128), (75,100,125)))
    assert result.shape == (1024,1024,3)
    assert np.count_nonzero(result) == 0
    assert identity['checkpoint_epoch'] == 57

    # a known normalized residual must become the correct byte-image increment
    with torch.no_grad():
        model.output.bias.fill_(0.02)
    torch.save({'model_config': {'channels': 4, 'blocks': 1, 'input_size': 128},
                'model_state': model.state_dict(), 'epoch': 57}, path)
    predict, _ = review.load_predictor(path, 'cpu')
    image = Image.new('RGB', (128,128), (75,100,125))
    assert np.allclose(predict(image), 0.02, atol=1e-6)
    assert np.array_equal(np.asarray(review.reconstruct(image, predict))[0,0], [80,105,130])
