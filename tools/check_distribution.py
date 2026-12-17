"""Check local distributions and optionally smoke-test an installed wheel.

No network calls or package installation are performed by this tool. Supply a
Python interpreter from a virtual environment where the wheel is installed.
"""
import argparse
import base64
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NAME = 'rotated_datasets_evaluation_pipeline'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def package_files(root):
    src = root / 'src'
    files = list(src.rglob('*.py')) + [p for p in (src / '_resources').rglob('*') if p.is_file()]
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in files}


def safe_name(name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name:
        raise ValueError(f'Unsafe archive name: {name}')
    return p


def check_wheel(wheel, source):
    expected = package_files(source)
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        if len(set(names)) != len(names) or z.testzip() is not None:
            raise ValueError('Duplicate or corrupt wheel member')
        for name in names:
            p = safe_name(name)
            if name not in expected and not p.parts[0].startswith(NAME + '-'):
                raise ValueError(f'Unexpected wheel member: {name}')
            if name not in expected and not p.parts[0].endswith('.dist-info'):
                raise ValueError(f'Unexpected distribution metadata: {name}')
        actual = {n for n in names if n.startswith('src/')}
        if actual != set(expected):
            raise ValueError(f'Package inventory mismatch: {actual ^ set(expected)}')
        for name, data in expected.items():
            if z.read(name) != data:
                raise ValueError(f'Wheel source mismatch: {name}')
        record = [n for n in names if n.endswith('.dist-info/RECORD')]
        if len(record) != 1:
            raise ValueError('Expected exactly one wheel RECORD')
        rows = list(csv.reader(io.StringIO(z.read(record[0]).decode('utf8'))))
        if len(rows) != len(names) or {r[0] for r in rows} != set(names):
            raise ValueError('Wheel RECORD inventory mismatch')
        for name, digest, size in rows:
            if name == record[0]:
                if digest or size:
                    raise ValueError('Unexpected RECORD self-hash')
                continue
            data = z.read(name)
            correct = 'sha256=' + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode('ascii').rstrip('=')
            if digest != correct or size != str(len(data)):
                raise ValueError(f'Invalid RECORD hash or size: {name}')
        entry = record[0].replace('RECORD', 'entry_points.txt')
        if '[console_scripts]\nrdep = src.cli:app' not in z.read(entry).decode('utf8').replace('\r\n', '\n'):
            raise ValueError('Missing rdep entry point')
    return {'wheel_files': len(names), 'package_files': len(expected), 'wheel_sha256': sha(wheel.read_bytes())}


def check_sdist(sdist, source):
    expected = package_files(source)
    seen = set()
    root_name = None
    docs = {p.relative_to(source).as_posix(): p.read_bytes()
            for p in (source / 'docs').rglob('*.md') if p.is_file()}
    if 'docs/README.md' not in docs:
        raise ValueError('Missing source documentation index')
    root_files = {'pyproject.toml','MANIFEST.in','LICENSE','README.md','CHANGELOG.md','CITATION.cff',
                  'main.py','requirements.txt','requirements-historical.txt','requirements-dev.txt','workspace.example.toml',
                  '.coveragerc','.coveragerc.full','PKG-INFO','setup.cfg'}
    with tarfile.open(sdist, 'r:gz') as t:
        for item in t:
            p = safe_name(item.name)
            if root_name is None:
                root_name = p.parts[0]
            if p.parts[0] != root_name or not (item.isfile() or item.isdir()):
                raise ValueError(f'Invalid source distribution member: {item.name}')
            if item.isdir():
                continue
            rel = PurePosixPath(*p.parts[1:]); name = rel.as_posix()
            if name in seen:
                raise ValueError(f'Duplicate sdist file: {name}')
            seen.add(name)
            if name in expected:
                if t.extractfile(item).read() != expected[name]:
                    raise ValueError(f'Sdist package mismatch: {name}')
            elif name in docs:
                if t.extractfile(item).read() != docs[name]:
                    raise ValueError(f'Sdist documentation mismatch: {name}')
            elif len(rel.parts) == 1 and name in root_files:
                pass
            elif rel.parts[0] in ('tests', 'tools') and rel.suffix == '.py':
                pass
            elif rel.parts[0] == 'configs' and rel.suffix == '.json':
                pass
            elif rel.parts[0] == NAME + '.egg-info' and (rel.suffix == '.txt' or name == NAME + '.egg-info/PKG-INFO'):
                pass
            else:
                raise ValueError(f'Unexpected sdist member: {name}')
        if not (set(expected) | set(docs) | {'pyproject.toml','LICENSE','README.md'}) <= seen:
            raise ValueError('Incomplete sdist')
    return {'sdist_files':len(seen), 'sdist_sha256':sha(sdist.read_bytes())}


# The child is isolated from checkout imports and checks the actual installed bytes.
INSTALLED_CHECK = r'''
import hashlib,json,sys,sysconfig
from pathlib import Path
from importlib.metadata import distribution
import src
from src.resources import DEFAULT_EXPECTED, RESOURCE_ROOT
from src.analysis.inventory import load_expected
from src.analysis.provenance import derivation_fingerprint
from src import __version__
root=Path(src.__file__).resolve().parent.parent
assert sys.prefix != sys.base_prefix, 'Use a virtual environment'
assert root.is_relative_to(Path(sys.prefix).resolve()), 'Not importing the installed wheel'
expected=json.loads(sys.argv[1])
for name,digest in expected.items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
assert {p.relative_to(root).as_posix() for p in (root/'src').rglob('*.py')} == {n for n in expected if n.endswith('.py')}
dist=distribution('rotated-datasets-evaluation-pipeline')
assert dist.version == __version__ == '7.0.0'
assert [(e.name,e.value) for e in dist.entry_points if e.group=='console_scripts']==[('rdep','src.cli:app')]
assert sum(len(load_expected(DEFAULT_EXPECTED,d,'publication')[0]) for d in ('MNIST','LEGO','GTSRB','GTSRB_RGB'))==58828
print(json.dumps({'version':__version__,'installed_root':str(root),'scripts':sysconfig.get_path('scripts'),'fingerprint':derivation_fingerprint()}))
'''


SYNTHETIC_FIXTURE = r'''
import json,sys
from pathlib import Path
import numpy as np
root=Path(sys.argv[1]); spec=Path(sys.argv[2]); models={}
for arch in ('vgg19','cyvgg19','resnet56','cyresnet56'):
    for polar in ('linear','log'):
        for angle in range(0,360,30):
            model=f'MNIST-{arch}-{polar}polar_rotated-{angle}'
            save=f'saves/{model}.pt'; models[model]=[]
            base=root/'json_MNIST'
            train=base/'train'/f'{model}_train.txt';train.parent.mkdir(parents=True,exist_ok=True)
            train.write_text(f"configuration: {{'dataset':'MNIST','model_save_path':'{save}'}}\n[Epoch 0] Train Loss: 1\nValidation loss: 0.3, Accuracy: 3/4 (75%)\nEpoch time: 2 s\n",encoding='utf8')
            for b in range(0,360,15):
                test=f'rotated-{b}'; models[model].append(test)
                folder=base/'confusion_matrices'/model/f'rotated-{angle}_test_on_{test}'
                folder.mkdir(parents=True); np.save(folder/'confusion_matrix.npy',np.array([[2,1],[0,1]]))
                log=base/'test'/model/f'{model}_test_on_{test}.txt';log.parent.mkdir(parents=True,exist_ok=True)
                log.write_text(f"configuration: {{'dataset':'MNIST','model_path':'{save}','output_dir':'{folder.as_posix()}'}}\nTest loss: .2, Accuracy: 3/4 (75%)\n",encoding='utf8')
spec.write_text(json.dumps({'schema':1,'panel':'publication','datasets':{'MNIST':{'classes':2,'models':models}}}),encoding='utf8')
'''


def installed_smoke(python, source, *, publication=None, raw=None, expected_panel=None, synthetic=False):
    expected = {name:sha(data) for name,data in package_files(source).items()}
    env = {k:v for k,v in os.environ.items() if not k.startswith('RDEP_') and k not in ('PYTHONPATH','PYTHONHOME')}
    env.update(MPLBACKEND='Agg', PYTHONUTF8='1')
    with tempfile.TemporaryDirectory(prefix='rdep-installed-') as tmp:
        cwd = Path(tmp)
        def run(*cmd):
            result = subprocess.run([str(x) for x in cmd],cwd=cwd,env=env,
                                    capture_output=True,text=True,encoding='utf8')
            if result.returncode:
                raise RuntimeError(f'Installed command failed ({result.returncode}): {result.stdout}\n{result.stderr}')
            return result.stdout.strip()
        details = json.loads(run(python,'-I','-c',INSTALLED_CHECK,json.dumps(expected)))
        scripts = Path(details['scripts'])
        executable = scripts / ('rdep.exe' if os.name=='nt' else 'rdep')
        if run(executable,'--version') != details['version']:
            raise ValueError('Incorrect console entry version')
        run(executable,'--help')
        workspace = cwd / 'workspace with spaces'
        run(executable,'init-workspace','--out',workspace)
        if not (workspace/'workspace.toml').is_file():
            raise ValueError('Missing workspace template')
        run(python,'-I','-m','src','--version')
        if publication is not None:
            details['publication_verify'] = run(executable,'publication-verify','--out',publication)
        if synthetic:
            if raw is not None or expected_panel is not None:
                raise ValueError('Choose external fixture or --synthetic, not both')
            raw, expected_panel = cwd/'raw', cwd/'expected.json'
            run(python,'-I','-c',SYNTHETIC_FIXTURE,raw,expected_panel)
        if raw is not None:
            if expected_panel is None:
                raise ValueError('Synthetic reproduction needs its declared expected panel')
            out=cwd/'publication'
            run(executable,'publication-run','--root',raw,'--out',out,'--expected-panel',expected_panel,'--dataset','MNIST')
            details['reproduction_verify']=run(executable,'publication-verify','--out',out)
            manifest=json.loads((out/'MANIFEST.json').read_text(encoding='utf8'))
            if manifest['derivation'] != details['fingerprint']:
                raise ValueError('Installed derivation fingerprint mismatch')
        # Recheck source bytes after operations; resources must remain immutable.
        after=json.loads(run(python,'-I','-c',INSTALLED_CHECK,json.dumps(expected)))
        if after!= {k:details[k] for k in after}:
            raise ValueError('Installed source changed during execution')
        details['smoke_pass']=True
        return details


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wheel',type=Path,required=True)
    p.add_argument('--sdist',type=Path,required=True)
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--python',type=Path,help='Interpreter of the installed wheel venv')
    p.add_argument('--publication',type=Path)
    p.add_argument('--raw',type=Path)
    p.add_argument('--expected-panel',type=Path)
    p.add_argument('--synthetic',action='store_true',help='Create and reproduce a synthetic panel with the installed wheel')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    paths={k: getattr(a,k).absolute() if getattr(a,k) is not None else None for k in ('python','publication','raw','expected_panel')}
    if a.python is None and (a.publication is not None or a.raw is not None or a.synthetic):
        p.error('--publication/--raw require --python')
    result=check_wheel(a.wheel,a.source)|check_sdist(a.sdist,a.source)
    if a.python is not None:
        result['installed']=installed_smoke(paths.pop('python'),a.source,synthetic=a.synthetic,**paths)
    print(json.dumps(result,indent=2))
    if a.out:
        a.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
