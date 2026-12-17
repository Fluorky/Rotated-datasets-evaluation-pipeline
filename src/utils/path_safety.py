"""Portable path validation for local, cooperative file operations."""
from pathlib import Path, PurePosixPath

_RESERVED = {'CON', 'PRN', 'AUX', 'NUL', 'CONIN$', 'CONOUT$'} | {
    prefix + digit for prefix in ('COM', 'LPT') for digit in '123456789¹²³'
}


def portable_relative(name: str) -> PurePosixPath:
    """Reject traversal, Windows aliases, ADS and non-portable components."""
    if not isinstance(name, str) or not name:
        raise ValueError(f'Unsafe relative path: {name!r}')
    parts = name.split('/')
    if any(not p or p in ('.', '..') or p.endswith((' ', '.'))
           or any(ord(c) < 32 or c in '<>:"\\|?*' for c in p)
           or p.split('.')[0].rstrip(' ').upper() in _RESERVED for p in parts):
        raise ValueError(f'Unsafe relative path: {name!r}')
    return PurePosixPath(*parts)


def redirected(path: Path) -> bool:
    """Recognize symlinks and Windows directory junctions (Python 3.12+)."""
    return path.is_symlink() or path.is_junction()


def ordinary_path(path: Path) -> Path:
    """Reject existing redirected components, including dangling links."""
    path = Path(path).absolute()
    for component in (path, *path.parents):
        if redirected(component):
            raise ValueError(f'Redirected path: {component}')
    return path.resolve()
