"""Validate raw, unnormalized confusion count matrices."""
import numpy as np


def validate_counts(cm):
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1] or cm.shape[0] == 0:
        raise ValueError(f'Expected a nonempty square matrix, got {cm.shape}')
    if cm.dtype.kind not in 'iuf':
        raise ValueError(f'Expected real numeric counts, got {cm.dtype}')
    if not np.isfinite(cm).all() or (cm < 0).any() or not np.equal(cm, np.floor(cm)).all():
        raise ValueError('Expected finite nonnegative integer counts')
    # Sum in float64 to avoid overflow of narrow integer dtypes.
    total = cm.sum(dtype=np.float64)
    if not np.isfinite(total) or total <= 0:
        raise ValueError('Expected positive finite support')
    return cm


def load_counts(path):
    cm = np.load(path, allow_pickle=False)
    if not isinstance(cm, np.ndarray):
        cm.close()
        raise ValueError('Expected a single NPY array, not an archive')
    return validate_counts(cm)
