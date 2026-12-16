"""Completion-marker diagnostic; markers alone do not prove epoch integrity."""
from pathlib import Path


def _check(folder, paths, marker):
    folder = Path(folder)
    paths = sorted(paths)
    if not paths:
        raise ValueError(f'No logs discovered in {folder}')
    failures = []
    for path in paths:
        try:
            if marker not in path.read_text(encoding='utf-8-sig'):
                failures.append(str(path.relative_to(folder)))
        except (OSError, UnicodeError) as exc:
            failures.append(f'{path.relative_to(folder)}: {exc}')
    if failures:
        raise ValueError(f'{len(failures)}/{len(paths)} logs missing marker or unreadable: {failures}')
    print(f'{len(paths)} logs contain completion marker (not a completeness proof).')


def check_training_logs(log_dir: Path, success_mark: str = 'Training Done!'):
    _check(log_dir, Path(log_dir).glob('*.txt'), success_mark)


def check_test_logs(test_dir: Path, success_mark: str = 'Confusion Matrix saved as:'):
    _check(test_dir, Path(test_dir).rglob('*.txt'), success_mark)
