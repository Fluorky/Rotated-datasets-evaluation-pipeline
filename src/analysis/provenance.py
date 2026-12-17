"""Portable fingerprints for derived scientific artifacts."""
import hashlib
from pathlib import Path
from src.utils.path_safety import redirected


def derivation_fingerprint():
    """Bind snapshots to actual derivation code, independent of CRLF checkout."""
    root = Path(__file__).resolve().parents[2]
    h = hashlib.sha256()
    for path in sorted((root / 'src').rglob('*.py')):
        h.update(path.relative_to(root).as_posix().encode() + b'\0')
        h.update(hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).digest())
    import json
    h.update(json.dumps(environment(), sort_keys=True).encode())
    return h.hexdigest()


def file_sha256(path):
    with Path(path).open('rb') as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _files(root):
    """Strictly confined tree: reject symlinks, including symlinked directories."""
    root = Path(root)
    if redirected(root) or not root.is_dir():
        raise ValueError('Expected an ordinary artifact directory')
    files = {}
    for path in sorted(root.rglob('*')):
        if redirected(path):
            raise ValueError(f'Redirected artifact: {path}')
        if path.is_file():
            key = path.relative_to(root).as_posix()
            if key != 'MANIFEST.json':
                files[key] = file_sha256(path)
        elif not path.is_dir():
            raise ValueError(f'Unsupported artifact: {path}')
    return files


def environment():
    import platform
    from importlib.metadata import version, PackageNotFoundError
    versions = {}
    for name in ('numpy', 'pandas', 'matplotlib', 'scipy', 'opencv-python', 'seaborn', 'pillow', 'fonttools'):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return {'python': platform.python_version(), 'platform': platform.system(),
            'libraries': versions}


def write_manifest(root, scope, **metadata):
    """Create a portable manifest for a finished, newly staged report."""
    import json
    root = Path(root)
    record = dict(metadata, schema=1, scope=scope, derivation=derivation_fingerprint(),
                  environment=environment(), files=_files(root))
    if not record['files']:
        raise ValueError('Empty artifact set')
    with (root / 'MANIFEST.json').open('x', encoding='utf8', newline='\n') as stream:
        json.dump(record, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    return record


def verify_manifest(root, *, scope=None):
    """Verify exact managed file set and content; never follow manifest paths."""
    import json
    root = Path(root)
    path = root / 'MANIFEST.json'
    if redirected(path):
        raise ValueError('Redirected manifest')
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f'Duplicate manifest field: {key}')
            result[key] = value
        return result
    record = json.loads(path.read_text(encoding='utf8'), object_pairs_hook=unique)
    if record.get('schema') != 1 or not isinstance(record.get('scope'), dict):
        raise ValueError('Unknown manifest schema or scope')
    if scope is not None and record['scope'] != scope:
        raise ValueError('Artifact scope mismatch')
    expected = record.get('files')
    if not isinstance(expected, dict) or not expected:
        raise ValueError('Missing artifact inventory')
    actual = _files(root)
    if expected != actual:
        raise ValueError(f'Artifact integrity failure: missing={sorted(expected.keys()-actual.keys())}, '
                         f'extra={sorted(actual.keys()-expected.keys())}, '
                         f'changed={sorted(k for k in actual.keys() & expected.keys() if actual[k]!=expected[k])}')
    return record
