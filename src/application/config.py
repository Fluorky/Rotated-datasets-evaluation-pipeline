"""Explicit, immutable workspace configuration. No directory changes or writes."""
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
import os
import tomllib

DATASET_CONFIG = {
    'MNIST': 'dataset_mnist_non_rotated',
    'GTSRB': 'dataset_GTSRB_non_rotated',
    'GTSRB_RGB': 'dataset_GTSRB_RGB_non_rotated',
    'LEGO': 'dataset_LEGO_non_rotated',
}


def normalize_dataset(value: str) -> str:
    normalized = value.strip().upper().replace('-', '_')
    if normalized not in DATASET_CONFIG:
        raise ValueError(f"Unsupported dataset: {value}. Expected one of: {', '.join(sorted(DATASET_CONFIG))}.")
    return normalized


def normalize_metric(value: str) -> str:
    normalized = value.strip().lower()
    if normalized not in {'micro', 'macro'}:
        raise ValueError('Unsupported metric. Expected: micro or macro.')
    return normalized


@dataclass(frozen=True)
class Workspace:
    root: Path
    logs_dir: Path
    dataset_dir: Path
    results_dir: Path
    db_path: Path
    exports_dir: Path
    scenarios_dir: Path

    @classmethod
    def load(cls, *, config: Path | None = None, workspace: Path | None = None,
             environ: Mapping[str, str] | None = None, cwd: Path | None = None) -> 'Workspace':
        """Precedence: explicit workspace/config, environment, TOML, defaults.

        Config workspace is relative to the TOML file; configured child paths
        are relative to the effective workspace. CLI paths use caller cwd.
        """
        env = os.environ if environ is None else environ
        cwd = Path.cwd() if cwd is None else Path(cwd).resolve()
        settings = {}
        config_value = config if config is not None else env.get('RDEP_CONFIG')
        anchor = cwd
        if config_value is not None:
            path = (cwd / Path(config_value).expanduser()).resolve()
            with path.open('rb') as stream:
                document = tomllib.load(stream)
            if set(document) != {'paths'} or not isinstance(document['paths'], dict):
                raise ValueError('Config must contain only a [paths] table')
            settings = document['paths']
            unknown = set(settings) - {'workspace','logs_dir','dataset_dir','results_dir','db_path','exports_dir','scenarios_dir'}
            if unknown:
                raise ValueError(f'Unknown config paths: {sorted(unknown)}')
            if any(not isinstance(v, str) or not v.strip() for v in settings.values()):
                raise ValueError('Config paths must be nonempty strings')
            anchor = path.parent
        def resolve(base, value):
            if not str(value).strip():
                raise ValueError('Workspace paths must not be empty')
            return (base / Path(value).expanduser()).resolve()
        if workspace is not None:
            root = resolve(cwd, workspace)
        elif 'RDEP_WORKSPACE' in env:
            root = resolve(cwd, env['RDEP_WORKSPACE'])
        else:
            root = resolve(anchor, settings.get('workspace', '.'))
        def child(name, default):
            return resolve(root, env.get('RDEP_'+name.upper(), settings.get(name, default)))
        results = child('results_dir', 'results')
        return cls(root, child('logs_dir', results/'log_files_from_slave/logs'),
                   child('dataset_dir', 'dataset'), results,
                   child('db_path', results/'db/experiment_logs.db'),
                   child('exports_dir', results/'exports'), child('scenarios_dir', 'configs/scenarios'))
