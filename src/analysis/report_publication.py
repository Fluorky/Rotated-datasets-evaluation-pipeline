"""Cooperative, immutable directory publication for reports and datasets."""
from contextlib import contextmanager
from pathlib import Path
import shutil
import tempfile


@contextmanager
def new_report(destination):
    """Publish a new directory only. A surviving lock signals interrupted work.

    This is a cooperative lock, not protection against arbitrary external writers.
    Existing reports are never intentionally replaced. Staging and publication
    use the same parent filesystem; a power loss is not a durability guarantee.
    """
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = destination.with_name(f'.{destination.name}.publish.lock')
    try:
        lock.touch(exist_ok=False)
    except FileExistsError as exc:
        raise RuntimeError(f'Active or interrupted publication: {destination}') from exc
    stage = None
    try:
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        stage = Path(tempfile.mkdtemp(prefix=f'.{destination.name}.stage-', dir=destination.parent))
        yield stage
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        stage.rename(destination)
    finally:
        if stage is not None and stage.exists():
            shutil.rmtree(stage)
        lock.unlink()
