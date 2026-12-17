"""Validated paired dataset artifacts with bounded-memory merge and provenance.

The lock is cooperative, not protection against external modifications. A crash
may leave the lock and staging folder; subsequent managed writes fail closed.
Historical complete pairs without sidecars are preserved, not certified.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import struct
import tempfile
import warnings

import numpy as np


@dataclass(frozen=True)
class Pair:
    images: Path
    labels: Path
    count: int
    shape: tuple
    image_dtype: str
    label_dtype: str
    fmt: str


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def validate_split(split):
    if split not in ('train', 'test'):
        raise ValueError(f'Unsupported split: {split!r}')


def idx_header(path, images):
    path = Path(path)
    fmt = '>IIII' if images else '>II'
    size = struct.calcsize(fmt)
    with path.open('rb') as stream:
        header = stream.read(size)
    if len(header) != size:
        raise ValueError(f'Truncated IDX header: {path}')
    values = struct.unpack(fmt, header)
    if values[0] != (2051 if images else 2049) or any(x <= 0 for x in values[1:]):
        raise ValueError(f'Invalid IDX magic or dimensions: {path}')
    expected = size + values[1] * (values[2]*values[3] if images else 1)
    if path.stat().st_size != expected:
        raise ValueError(f'IDX payload size mismatch: {path}')
    return values


def inspect_pair(images, labels, fmt):
    images, labels = Path(images), Path(labels)
    if fmt == 'ubyte':
        _, count, rows, cols = idx_header(images, True)
        _, n = idx_header(labels, False)
        if count != n:
            raise ValueError('IDX image/label count mismatch')
        return Pair(images, labels, count, (rows, cols), '|u1', '|u1', fmt)
    if fmt != 'npy':
        raise ValueError(f'Unknown format: {fmt}')
    x = np.load(images, mmap_mode='r', allow_pickle=False)
    y = np.load(labels, mmap_mode='r', allow_pickle=False)
    try:
        if x.ndim not in (3, 4) or y.ndim != 1 or not len(x) or len(x) != len(y) or any(d <= 0 for d in x.shape):
            raise ValueError('NPY image/label count or shape mismatch')
        if x.dtype.kind not in 'buif' or y.dtype.kind not in 'ui':
            raise ValueError('Unsupported image or label dtype')
        if np.any(y < 0):
            raise ValueError('Negative class labels')
        if x.dtype.kind == 'f':
            for i in range(len(x)):
                if not np.isfinite(x[i]).all():
                    raise ValueError('Nonfinite image values')
        return Pair(images, labels, len(x), tuple(x.shape[1:]), x.dtype.str, y.dtype.str, fmt)
    finally:
        del x, y


def idx_source(folder, split):
    validate_split(split)
    folder = Path(folder)
    candidates = [split] if split == 'train' else ['test', 't10k']
    pairs = [(folder/f'{s}-images-idx3-ubyte', folder/f'{s}-labels-idx1-ubyte') for s in candidates]
    present = [(a,b) for a,b in pairs if a.exists() or b.exists()]
    if len(present) != 1 or not all(p.is_file() for p in present[0]):
        raise ValueError(f'Missing, incomplete or ambiguous IDX split {split}: {folder}')
    return inspect_pair(*present[0], 'ubyte')


def idx_labels_for_image(image, split):
    validate_split(split)
    image = Path(image)
    prefix = image.name.removesuffix('-images-idx3-ubyte')
    if prefix not in ([split] if split == 'train' else ['test','t10k']):
        raise ValueError(f'Unexpected image split: {image}')
    # The rotation pipeline normalizes test aliases; do not silently select two.
    candidates = [image.parent/f'{s}-labels-idx1-ubyte' for s in ([split] if split=='train' else ['test','t10k'])]
    found = [p for p in candidates if p.is_file()]
    if len(found) != 1:
        raise ValueError(f'Missing or ambiguous IDX labels for {image}')
    return found[0]


def output_pair(folder, split, fmt):
    validate_split(split)
    folder = Path(folder)
    names = (f'{split}_images.npy', f'{split}_labels.npy') if fmt=='npy' else (
        f'{split}-images-idx3-ubyte', f'{split}-labels-idx1-ubyte')
    return tuple(folder/n for n in names)


def proof_path(folder, split):
    validate_split(split)
    return Path(folder)/f'{split}_generation.json'


def lock_path(folder, split):
    return Path(folder)/f'.{split}_generation.lock'


def _stamp(path):
    st = path.stat()
    return st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino


class Evidence:
    """Ordered source hashes, with a cheap change check before publication."""
    def __init__(self, pairs):
        self.stamps = {}
        self.records = []
        for p in pairs:
            record = {'count':p.count, 'shape':list(p.shape), 'format':p.fmt,
                      'image_dtype':p.image_dtype, 'label_dtype':p.label_dtype}
            for key, path in [('images',p.images),('labels',p.labels)]:
                before = _stamp(path)
                record[key] = sha256(path)
                if _stamp(path)!=before:
                    raise ValueError(f'Source changed while hashing: {path}')
                self.stamps[path] = before
            split = p.images.name.split('_')[0].split('-')[0]
            if split in ('train','test'):
                folder = p.images.parent
                if lock_path(folder,split).exists():
                    raise RuntimeError(f'Active or interrupted source generation: {folder}/{split}')
                proof = proof_path(folder,split)
                if proof.exists():
                    stored = json.loads(proof.read_text(encoding='utf8'))
                    if stored.get('outputs') != {p.images.name:record['images'],p.labels.name:record['labels']}:
                        raise ValueError(f'Source integrity mismatch: {folder}/{split}')
            self.records.append(record)

    def check(self):
        for path, stamp in self.stamps.items():
            if _stamp(path)!=stamp:
                raise ValueError(f'Source changed during generation: {path}')

    def contract(self, operation, **settings):
        # Bind only generation code and relevant runtime, not unrelated plots.
        import sys
        handler = Path(__file__).with_name('handler.py')
        code = {p.name:hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
                for p in (Path(__file__),handler)}
        import cv2, PIL
        return {'schema':2, 'operation':operation, 'settings':settings, 'sources':self.records,
                'implementation':code, 'runtime':{'python':list(sys.version_info[:3]),
                    'numpy':np.__version__,'opencv':cv2.__version__,'pillow':PIL.__version__}}


def pair_state(folder, split, fmt, contract=None, *, ignore_lock=False, warn=True):
    folder = Path(folder)
    if not ignore_lock and lock_path(folder,split).exists():
        raise RuntimeError(f'Active or interrupted generation: {folder}/{split}')
    pair = output_pair(folder,split,fmt)
    proof = proof_path(folder,split)
    exists = [p.exists() for p in pair]
    if not any(exists):
        if proof.exists():
            record = json.loads(proof.read_text(encoding='utf8'))
            if record.get('schema') != 2 or contract is None or record.get('contract') != contract:
                raise ValueError(f'Generation provenance mismatch: {folder}/{split}')
        return 'missing'
    if not all(exists):
        raise RuntimeError(f'Partial {fmt.upper()} output: {folder}/{split}')
    inspect_pair(*pair,fmt)
    if not proof.exists():
        if warn:
            warnings.warn(f'Preserving unverified legacy dataset {folder}/{split}',RuntimeWarning,stacklevel=2)
        return 'legacy'
    record = json.loads(proof.read_text(encoding='utf-8'))
    if record.get('outputs') != {p.name:sha256(p) for p in pair}:
        raise ValueError(f'Output integrity mismatch: {folder}/{split}')
    if record.get('schema') != 2:
        if warn:
            warnings.warn(f'Preserving older provenance schema: {folder}/{split}',RuntimeWarning,stacklevel=2)
        return 'legacy'
    if contract is not None and record.get('contract') != contract:
        raise ValueError(f'Generation provenance mismatch: {folder}/{split}')
    return 'verified'


def publish_pair(folder, split, fmt, evidence, contract, writer, *, overwrite=False):
    """Stage and validate both payloads before replacing any existing output.

    Restore old payloads after a caught exception. An abrupt termination is
    detected by the surviving lock; it is not an atomic two-file filesystem commit.
    """
    folder = Path(folder)
    pair = output_pair(folder,split,fmt)
    source_paths = {p.resolve() for p in evidence.stamps}
    if any(p.resolve() in source_paths for p in pair):
        raise ValueError('Generation output aliases source')
    folder.mkdir(parents=True,exist_ok=True)
    lock = lock_path(folder,split)
    if any(p.is_symlink() for p in (*pair,proof_path(folder,split),lock)):
        raise ValueError('Symlinked generation output')
    try:
        with lock.open('x',encoding='utf8') as stream:
            stream.write('Managed generation; do not remove until recovery is complete.\n')
    except FileExistsError as exc:
        raise RuntimeError(f'Active or interrupted generation: {lock}') from exc
    cleanup = True
    stage = None
    try:
        if not overwrite and pair_state(folder,split,fmt,contract,ignore_lock=True)!='missing':
            return False
        stage = Path(tempfile.mkdtemp(prefix=f'.{split}-stage-',dir=folder))
        staged = output_pair(stage,split,fmt)
        writer(*staged)
        inspect_pair(*staged,fmt)
        evidence.check()
        proof = proof_path(stage,split)
        proof.write_text(json.dumps({'schema':2,'contract':contract,
                                     'outputs':{p.name:sha256(p) for p in staged}},indent=2),encoding='utf8')
        evidence.check()
        targets = (*pair,proof_path(folder,split))
        backup = stage/'previous';backup.mkdir()
        moved, installed = [],[]
        try:
            for dest in targets:
                if dest.exists():
                    dest.replace(backup/dest.name);moved.append(dest)
            for source,dest in zip((*staged,proof),targets):
                source.replace(dest);installed.append(dest)
        except BaseException:
            try:
                for dest in reversed(installed):dest.unlink()
                for dest in reversed(moved):(backup/dest.name).replace(dest)
            except BaseException:
                cleanup = False
                raise
            raise
        return True
    finally:
        if cleanup:
            if stage is not None:shutil.rmtree(stage)
            lock.unlink()


def validate_merge(pairs):
    if not pairs:
        raise ValueError('No merge sources')
    if len({(p.images.resolve(),p.labels.resolve()) for p in pairs})!=len(pairs):
        raise ValueError('Duplicate merge source')
    if len({(p.fmt,p.shape,p.image_dtype,p.label_dtype) for p in pairs})!=1:
        raise ValueError('Incompatible merge shape or dtype')


def write_merge(pairs, images_out, labels_out):
    """Merge in source order without concatenating the whole corpus in RAM."""
    validate_merge(pairs)
    first=pairs[0]; count=sum(p.count for p in pairs)
    if first.fmt=='ubyte':
        with Path(images_out).open('wb') as images, Path(labels_out).open('wb') as labels:
            images.write(struct.pack('>IIII',2051,count,*first.shape))
            labels.write(struct.pack('>II',2049,count))
            for pair in pairs:
                for path,output,offset in [(pair.images,images,16),(pair.labels,labels,8)]:
                    with path.open('rb') as source:
                        source.seek(offset);shutil.copyfileobj(source,output,1024*1024)
        return
    images=np.lib.format.open_memmap(images_out,mode='w+',dtype=first.image_dtype,shape=(count,*first.shape))
    labels=np.lib.format.open_memmap(labels_out,mode='w+',dtype=first.label_dtype,shape=(count,))
    start=0
    try:
        for pair in pairs:
            x=np.load(pair.images,mmap_mode='r',allow_pickle=False)
            y=np.load(pair.labels,mmap_mode='r',allow_pickle=False)
            try:
                # Copy in bounded chunks (about 8 MiB of image data).
                step=max(1,8*1024*1024//max(1,x[0].nbytes))
                for i in range(0,pair.count,step):
                    end=min(i+step,pair.count)
                    images[start+i:start+end]=x[i:end];labels[start+i:start+end]=y[i:end]
            finally:del x,y
            start+=pair.count
        images.flush();labels.flush()
    finally:del images,labels


def merge_pairs(input_dirs, out_dir, splits, fmt, *, overwrite=False):
    """Validate every source split before generating any output."""
    plans=[]
    if not splits or len(set(splits)) != len(splits):
        raise ValueError('Invalid or duplicate merge splits')
    states=[]
    for split in splits:
        validate_split(split)
        pairs=[idx_source(d,split) if fmt=='ubyte' else inspect_pair(*output_pair(d,split,fmt),fmt)
               for d in input_dirs]
        validate_merge(pairs)
        evidence=Evidence(pairs);contract=evidence.contract('merge',split=split,format=fmt)
        if not overwrite:
            states.append(pair_state(out_dir,split,fmt,contract))
        plans.append((split,pairs,evidence,contract))
    if 'legacy' in states and 'missing' in states:
        raise ValueError('Cannot resume unverified legacy merge')
    for split,pairs,evidence,contract in plans:
        publish_pair(out_dir,split,fmt,evidence,contract,
                     lambda a,b,pairs=pairs:write_merge(pairs,a,b),overwrite=overwrite)
