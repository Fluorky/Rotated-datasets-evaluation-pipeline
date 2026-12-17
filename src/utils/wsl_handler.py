"""Local WSL file transfer helpers; no in-place writes through links."""
import os
from pathlib import Path
import shutil
import tempfile

from src.utils.path_safety import ordinary_path, portable_relative, redirected


def _roots(source, destination):
    source = ordinary_path(Path(source))
    destination = ordinary_path(Path(destination))
    if not source.is_dir():
        raise FileNotFoundError(source)
    if source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ValueError('Source and destination must be disjoint trees')
    if destination.exists() and not destination.is_dir():
        raise NotADirectoryError(destination)
    return source, destination


def _inventory(source, destination, *, logs_only):
    plan = []
    aliases = set()
    for root, dirs, files in os.walk(source, followlinks=False, onerror=_raise):
        root = Path(root)
        for name in sorted(dirs + files):
            if logs_only and name in files and name.startswith('launcher_'):
                continue
            src = root / name
            rel = portable_relative(src.relative_to(source).as_posix())
            if rel.as_posix().casefold() in aliases:
                raise ValueError(f'Case-colliding source: {src}')
            aliases.add(rel.as_posix().casefold())
            if redirected(src) or not (src.is_dir() or src.is_file()):
                raise ValueError(f'Unsupported source: {src}')
            dst = ordinary_path(destination / rel)
            if dst.exists() and (src.is_dir() != dst.is_dir() or not (dst.is_dir() or dst.is_file())):
                raise ValueError(f'Conflicting destination: {dst}')
            plan.append((src, dst, src.is_dir()))
    return plan


def _raise(error):
    raise error


def _copy_file(src, dst, overwrite):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not overwrite:
        return
    # Replace the directory entry, not the contents of a possible hard link.
    with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        shutil.copy2(src, temp)
        if redirected(dst):
            raise ValueError(f'Redirected destination: {dst}')
        if dst.exists() and not overwrite:
            return
        temp.replace(dst)
    finally:
        temp.unlink(missing_ok=True)


def copy_to_wsl_ubuntu_raw(source_folder, wsl_raw_folder, *, overwrite=False):
    """Publish a complete copy; replacing an existing tree needs explicit opt-in.

    Cooperative local operation; not safe against concurrent hostile writers.
    """
    source, destination = _roots(source_folder, wsl_raw_folder)
    if destination.exists() and not overwrite:
        raise FileExistsError(destination)
    _inventory(source, destination, logs_only=False)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix='.wsl-copy-', dir=destination.parent))
    stage, backup = tmp/'new', tmp/'previous'
    try:
        shutil.copytree(source, stage)
        if destination.exists():
            if not overwrite:
                raise FileExistsError(destination)
            destination.rename(backup)
        try:
            stage.rename(destination)
        except BaseException:
            if backup.exists():
                backup.rename(destination)
            raise
    except BaseException:
        # If rollback itself failed, retain the previous tree for recovery.
        if not backup.exists():
            shutil.rmtree(tmp)
        raise
    shutil.rmtree(tmp)
    print(f'Copied merged dataset to WSL raw folder: {destination}')


def sync_wsl_logs(source_folder, dest_folder, overwrite=False):
    source, destination = _roots(source_folder, dest_folder)
    plan = _inventory(source, destination, logs_only=True)
    destination.mkdir(parents=True, exist_ok=True)
    for src, dst, directory in plan:
        if directory:
            dst.mkdir(parents=True, exist_ok=True)
        else:
            _copy_file(src, dst, overwrite)
