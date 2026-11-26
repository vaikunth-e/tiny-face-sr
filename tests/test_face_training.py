"""Verify actual optimizer continuation and eight-times composition"""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import pytest
from tinysr.common.io import sha256


def test_model_shape_and_initial_baseline():
    torch = pytest.importorskip('torch')
    from tinysr.models.face_sr import FaceSR
    model = FaceSR(4,1)
    low=torch.rand(1,3,8,8); base=torch.rand(1,3,64,64)
    assert torch.equal(model(low,base),base)
    assert sum(p.numel() for p in FaceSR().parameters()) == 1665283


def test_resumed_training_matches_uninterrupted(tmp_path):
    torch = pytest.importorskip('torch')
    from tinysr.training.face_sr import run
    torch.set_num_threads(1)
    data=tmp_path/'data'; data.mkdir()
    rows=[]
    pixels=np.zeros((1024,1024,3),dtype=np.uint8)
    pixels[:,:,0]=np.arange(1024,dtype=np.uint16)[None,:] % 256
    pixels[:,:,1]=np.arange(1024,dtype=np.uint16)[:,None] % 256
    for i,split in enumerate(['train','train','val']):
        p=data/f'{i}.png'; Image.fromarray(pixels).save(p)
        rows.append({'id':i,'split':split,'path':p.name,'sha256':sha256(p)})
    (data/'pairs.json').write_text(json.dumps({'rows':rows}))
    cfg=json.loads(Path('configs/face_sr.json').read_text())
    cfg.update(channels=4,blocks=1,batch_size=2,checkpoint_every=1,maximum_epochs=2)
    run(data,tmp_path/'continuous',cfg,'cpu',2)
    run(data,tmp_path/'resumed',cfg,'cpu',1)
    run(data,tmp_path/'resumed',cfg,'cpu',1)
    a=torch.load(tmp_path/'continuous/last.pt',weights_only=True)
    b=torch.load(tmp_path/'resumed/last.pt',weights_only=True)
    assert a['state']==b['state']
    assert all(torch.equal(value,b['model'][key]) for key,value in a['model'].items())
    assert not (tmp_path/'resumed.training.lock').exists()
    assert (tmp_path/'resumed/metrics_only.zip').exists()
    assert (tmp_path/'resumed/local_only/review/validation_001.png').exists()
    cfg['learning_rate']=0.0002
    with pytest.raises(ValueError,match='Resume'):
        run(data,tmp_path/'resumed',cfg,'cpu',1)


def test_eight_times_zero_correction_preserves_bicubic():
    pytest.importorskip('cv2')
    from tinysr.camera.alignment import compose_aligned, crop_from_rectangle
    source=Image.new('RGB',(320,240),(100,50,70))
    output=compose_aligned(source,crop_from_rectangle((100,50,120,120)),
        lambda _:np.zeros((1024,1024,3)),size=128,scale=8)
    assert output.size==(2560,1920)
    assert np.array_equal(np.asarray(output),np.asarray(source.resize(output.size,Image.Resampling.BICUBIC)))


def test_preparation_excludes_test_and_detects_changed_data(tmp_path):
    from tinysr.training.face_sr import prepare
    source=tmp_path/'originals';source.mkdir()
    for i in (1,2,3):
        Image.new('RGB',(1024,1024),(30*i,40,50)).save(source/f'{i}.png')
    manifest=tmp_path/'membership.json'
    manifest.write_text(json.dumps({'pairs':[{'id':1,'split':'train'},{'id':2,'split':'val'},{'id':3,'split':'test'}]}))
    output=tmp_path/'staged'
    prepare(source,output,manifest)
    rows=json.loads((output/'pairs.json').read_text())['rows']
    assert [r['id'] for r in rows]==[1,2]
    prepare(source,output,manifest)
    (output/'train/00001.png').write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed'):
        prepare(source,output,manifest)
