"""Validated image inventory and bounded-memory conversion to managed pairs."""
from numbers import Integral
from pathlib import Path, PureWindowsPath
import hashlib
import struct

import numpy as np
from PIL import Image

from src.utils.dataset_artifacts import Evidence, _stamp, sha256, publish_pair


def confined_image(root, relative):
    root = Path(root).resolve()
    name = str(relative)
    win = PureWindowsPath(name)
    rel = Path(name.replace('\\', '/'))
    if rel.is_absolute() or win.drive or win.root or '..' in rel.parts:
        raise ValueError(f'Unsafe source image path: {name}')
    path = root / rel
    if path.resolve() != path or not path.is_relative_to(root):
        raise ValueError(f'Redirected source image: {name}')
    if not path.is_file():
        raise FileNotFoundError(f'Cannot write dataset because source images are missing: {path}')
    return path


def class_entries(image_dir, *, classes=43):
    root = Path(image_dir)
    if not root.exists():
        raise FileNotFoundError(root)
    if not root.is_dir():
        raise NotADirectoryError(root)
    result = []
    labels = set()
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        try:
            label = int(folder.name)
        except ValueError:
            raise ValueError(f'Invalid class directory: {folder}') from None
        if not 0 <= label < classes or label in labels:
            raise ValueError(f'Invalid or duplicate class index: {folder}')
        labels.add(label)
        files = sorted(folder.glob('*.png'))
        if not files:
            raise ValueError(f'Empty class directory: {folder}')
        result.extend((p.relative_to(root).as_posix(), label) for p in files)
    if not result:
        raise ValueError(f'No valid PNG images found in {root}')
    return result


class ImageEvidence(Evidence):
    """Record exact ordered source bytes and their assigned numeric labels."""
    def __init__(self, root, entries, *, max_label=255, allow_corrupt=False):
        self.stamps = {}
        self.records = []
        self.selected = []
        self.excluded = []
        root = Path(root).resolve()
        for name,label in entries:
            if isinstance(label,bool) or not isinstance(label,Integral) or not 0 <= label <= max_label:
                raise ValueError(f'Invalid class index: {label!r}')
            path = confined_image(root,name)
            if path in self.stamps:
                raise ValueError(f'Duplicate source image: {name}')
            before = _stamp(path)
            digest = sha256(path)
            if _stamp(path) != before:
                raise ValueError(f'Source changed while hashing: {path}')
            self.stamps[path] = before
            record = {'path':path.relative_to(root).as_posix(), 'label':int(label), 'sha256':digest}
            if allow_corrupt:
                try:
                    with Image.open(path) as im:
                        im.load()
                except (OSError,ValueError) as exc:
                    record['excluded'] = 'unreadable image'
                    self.records.append(record)
                    self.excluded.append(path)
                    print(f'Skipping {path}: {exc}')
                    continue
            self.records.append(record)
            self.selected.append((path,int(label)))
        if not self.selected:
            raise ValueError('No valid images selected')
        self.check()

    def contract(self, operation, **settings):
        record = super().contract(operation, **settings)
        record['implementation']['image_sources.py'] = hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
        return record


def write_images(entries, image_dir, output_prefix, *, size, mode, resample=None,
                 max_label=255, allow_corrupt=False, overwrite=False):
    """Do not publish partial pairs or silently change an existing dataset."""
    if len(size)!=2 or any(isinstance(v,bool) or not isinstance(v,Integral) or v<=0 for v in size):
        raise ValueError('Invalid image dimensions')
    rows, cols = map(int,size)
    output = Path(output_prefix)
    fmt = 'npy' if mode=='RGB' else 'ubyte'
    evidence = ImageEvidence(image_dir,entries,max_label=max_label,allow_corrupt=allow_corrupt)
    contract = evidence.contract('decode_images',split=output.name,mode=mode,size=[rows,cols],
                                 resample=None if resample is None else int(resample),
                                 allow_corrupt=allow_corrupt)
    n = len(evidence.selected)
    def decode(path):
        with Image.open(path) as im:
            return np.array(im.convert(mode).resize((cols,rows),resample),dtype=np.uint8)
    def writer(x,y):
        if fmt=='ubyte':
            with x.open('wb') as images,y.open('wb') as labels:
                images.write(struct.pack('>IIII',2051,n,rows,cols))
                labels.write(struct.pack('>II',2049,n))
                for path,label in evidence.selected:
                    images.write(decode(path).tobytes())
                    labels.write(bytes([label]))
        else:
            images = np.lib.format.open_memmap(x,mode='w+',dtype=np.uint8,shape=(n,rows,cols,3))
            try:
                for i,(path,label) in enumerate(evidence.selected):
                    images[i] = decode(path)
                images.flush()
            finally:
                del images
            np.save(y,np.array([label for path,label in evidence.selected],dtype=np.uint8))
    publish_pair(output.parent,output.name,fmt,evidence,contract,writer,overwrite=overwrite)
    if evidence.excluded:
        print(f'Skipped {len(evidence.excluded)} unreadable image(s) from {image_dir}')
