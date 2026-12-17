import json
from pathlib import Path
import struct
import zipfile

import numpy as np
import pytest
from PIL import Image

from src.datasets import gtsrb, gtsrb_rgb, lego
from src.utils.dataset_artifacts import inspect_pair, pair_state


def image(path, value=80):
    path.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(np.full((8,12,3),value,dtype=np.uint8)).save(path)


@pytest.mark.parametrize('loader,fmt',[(gtsrb,'ubyte'),(gtsrb_rgb,'npy')])
def test_gtsrb_managed_conversion_and_order(tmp_path,loader,fmt):
    root=tmp_path/'images';image(root/'00001'/'b.png',30);image(root/'00001'/'a.png',80);image(root/'00002'/'c.png',100)
    out=tmp_path/'out'/'train';loader.save_as_idx(root,out)
    assert pair_state(out.parent,'train',fmt)=='verified'
    if fmt=='ubyte':
        x=out.parent/'train-images-idx3-ubyte';y=out.parent/'train-labels-idx1-ubyte'
        assert list(y.read_bytes()[8:])==[1,1,2]
        assert x.read_bytes()[16:16+1024]==bytes([80])*1024
    else:
        x=out.parent/'train_images.npy';y=out.parent/'train_labels.npy'
        assert np.load(y).tolist()==[1,1,2]
        assert np.all(np.load(x)[0]==80)
    assert inspect_pair(x,y,fmt).count==3
    previous=x.read_bytes();loader.save_as_idx(root,out);assert x.read_bytes()==previous
    image(root/'00001'/'a.png',99)
    with pytest.raises(ValueError,match='provenance'):loader.save_as_idx(root,out)
    assert x.read_bytes()==previous
    loader.save_as_idx(root,out,overwrite=True)
    assert x.read_bytes()!=previous


@pytest.mark.parametrize('loader',[gtsrb,gtsrb_rgb])
@pytest.mark.parametrize('error',['corrupt','negative','overflow','duplicate_class','empty_class','nonclass'])
def test_gtsrb_rejects_bad_source_without_publishing(tmp_path,loader,error):
    root=tmp_path/'images';image(root/'1'/'ok.png')
    if error=='corrupt':(root/'1'/'bad.png').write_bytes(b'broken')
    elif error=='negative':image(root/'-1'/'x.png')
    elif error=='overflow':image(root/'43'/'x.png')
    elif error=='duplicate_class':image(root/'00001'/'x.png')
    elif error=='empty_class':(root/'2').mkdir()
    else:(root/'unlabeled').mkdir()
    out=tmp_path/'out'/'train'
    with pytest.raises((ValueError,OSError)):loader.save_as_idx(root,out)
    assert not list(out.parent.glob('*'))


def test_rgb_legacy_exclusions_are_recorded(tmp_path):
    root=tmp_path/'images';image(root/'1'/'ok.png');(root/'1'/'bad.png').write_bytes(b'x')
    out=tmp_path/'out'/'train';gtsrb_rgb.save_as_idx(root,out,allow_corrupt=True)
    proof=json.loads((out.parent/'train_generation.json').read_text())
    assert proof['contract']['settings']['allow_corrupt'] is True
    assert sum('excluded' in r for r in proof['contract']['sources'])==1
    assert np.load(out.parent/'train_labels.npy').tolist()==[1]


@pytest.mark.parametrize('failure',['missing','bad_label','fraction','traversal','collision','corrupt'])
def test_prepare_split_rejects_invalid_inventory(tmp_path,failure):
    root=tmp_path/'raw';image(root/'a'/'x.png');image(root/'b'/'x.png')
    row='1,a/x.png\n'
    if failure=='missing':row+='2,missing.png\n'
    elif failure=='bad_label':row+='-1,b/x.png\n'
    elif failure=='fraction':row+='1.2,b/x.png\n'
    elif failure=='traversal':row+='1,../outside.png\n'
    elif failure=='collision':row+='1,b/x.png\n'
    else:(root/'b'/'x.png').write_bytes(b'bad');row+='2,b/x.png\n'
    source=tmp_path/'split.csv';source.write_text('ClassId,Path\n'+row)
    target=tmp_path/'prepared'
    with pytest.raises((ValueError,OSError)):gtsrb.prepare_split(source,root,target)
    assert not target.exists()


def test_prepare_split_good_and_archive(tmp_path):
    root=tmp_path/'raw';root.mkdir()
    for split in ('Train','Test'):
        with zipfile.ZipFile(root/f'{split}.zip','w') as z:z.writestr('1/metadata.txt','sample')
    gtsrb.extract_archives(root)
    assert (root/'Train/1/metadata.txt').read_text()=='sample'
    gtsrb.extract_archives(root)
    image(root/'Train'/'1'/'x.png');source=root/'Train.csv';source.write_text('ClassId,Path\n1,Train/1/x.png\n')
    target=tmp_path/'prepared';gtsrb.prepare_split(source,root,target)
    assert Image.open(target/'00001/x.png').size==(32,32)
    with pytest.raises(FileExistsError):gtsrb.prepare_split(source,root,target)


@pytest.mark.parametrize('member',['../escape','C:/escape','..\\escape'])
def test_zip_extraction_confined(tmp_path,member):
    with zipfile.ZipFile(tmp_path/'Train.zip','w') as z:z.writestr(member,'bad')
    with pytest.raises(ValueError):gtsrb.extract_archives(tmp_path)
    assert not (tmp_path/'Train').exists()


def test_lego_inventory_split_and_idx(tmp_path):
    names=[f'{cls} tile {i}.png' for cls in ('a','b') for i in range(5)]
    source=tmp_path/'labels.txt';source.write_text('\n'.join(names))
    entries,mapping=lego.parse_validation_file(source)
    assert mapping=={'a tile':0,'b tile':1}
    train,test=lego.stratified_split(entries,.8,seed=5)
    assert (train,test)==lego.stratified_split(entries,.8,seed=5)
    assert {p for p,_ in train}.isdisjoint({p for p,_ in test})
    assert sorted(train+test)==sorted(entries)
    for name in names:image(tmp_path/'images'/name)
    out=tmp_path/'out'/'train';lego.write_idx_streaming(train,tmp_path/'images',out,img_size=(8,9))
    pair=lego.sanity_check_idx(out.parent/'train-images-idx3-ubyte',out.parent/'train-labels-idx1-ubyte')
    assert pair.count==8 and pair.shape==(8,9)
    assert pair_state(out.parent,'train','ubyte')=='verified'


@pytest.mark.parametrize('entries,ratio', [([], .8),([('a',0)],.8),([('a',0),('a',0)],.5),([('a',0),('b',0)],1)])
def test_lego_split_fails_closed(entries,ratio):
    with pytest.raises(ValueError):lego.stratified_split(entries,ratio)


@pytest.mark.parametrize('label',[1.2,-1,256,True])
def test_lego_invalid_label(tmp_path,label):
    image(tmp_path/'images'/'x.png')
    with pytest.raises(ValueError):lego.write_idx_streaming([('x.png',label)],tmp_path/'images',tmp_path/'out'/'train')
    assert not (tmp_path/'out').exists()
