"""External regression specifications for V5.3, expected to fail on that baseline.
Run from repository root with PYTHONPATH set to the repo and pytest on this file.
These are synthetic cases, not evidence that the historical panel was contaminated.
"""
import sqlite3
import numpy as np
import pytest
from src.analysis import log_ingestor as li, matrix_analyzer as ma
from src.analysis import epoch_metrics, angular_csv, learning_matrix


def make_panel(root, dataset='GTSRB', scenario='rotated-0', metadata_dataset='GTSRB'):
    model = f'GTSRB-custom-vgg19-logpolar_{scenario}'
    case = f'{scenario}_test_on_rotated-60'
    base = root / 'json_GTSRB'
    save = f'saves/{model}.pt'
    train = base / 'train' / f'{model}_train.txt'
    train.parent.mkdir(parents=True)
    train.write_text(f"configuration: {{'model_save_path':'{save}', 'dataset':'{metadata_dataset}'}}\n[Epoch 0] Train Loss: 1\nElapsed time: 2 sec\n", encoding='utf8')
    cm = base / 'confusion_matrices' / model / case
    cm.mkdir(parents=True)
    np.save(cm / 'confusion_matrix.npy', np.eye(2, dtype=int))
    test = base / 'test' / model / f'{model}_test_on_rotated-60.txt'
    test.parent.mkdir(parents=True)
    test.write_text(f"configuration: {{'model_path':'{save}', 'dataset':'{metadata_dataset}', 'output_dir':'{cm.as_posix()}'}}\n", encoding='utf8')
    return train, test


def ingest(root):
    return li.ingest_panel(root, root/'audit.sqlite', 'GTSRB', 'publication', 'micro')


def test_conflicting_dataset_must_not_enter_panel(tmp_path):
    make_panel(tmp_path, scenario='dataset_MNIST_non_rotated', metadata_dataset='MNIST')
    with pytest.raises(ValueError):
        ingest(tmp_path)


def test_one_sided_explicit_run_id_is_not_verified(tmp_path):
    train, _ = make_panel(tmp_path)
    train.write_text(train.read_text(encoding='utf8').replace("{'model_save_path'", "{'run_id':'r1', 'model_save_path'"), encoding='utf8')
    try:
        snapshot = ingest(tmp_path)
    except ValueError:
        return
    report = ma.export_panel(tmp_path/'audit.sqlite', snapshot, tmp_path/'report')
    assert report['eligible'] == 0


def test_same_snapshot_must_detect_or_repair_modified_rows(tmp_path):
    make_panel(tmp_path)
    snap = ingest(tmp_path)
    with sqlite3.connect(tmp_path/'audit.sqlite') as db:
        db.execute('UPDATE quality SET accuracy=0.25')
    try:
        assert ingest(tmp_path) == snap
    except (ValueError, sqlite3.DatabaseError):
        return
    with sqlite3.connect(tmp_path/'audit.sqlite') as db:
        assert db.execute('SELECT accuracy FROM quality').fetchone()[0] == 1.0


def test_unqualified_accuracy_must_not_be_invented_as_training(tmp_path):
    path = tmp_path/'train.txt'
    path.write_text('[Epoch 0] Train Loss: 1\nValidation loss: 0.5\nAccuracy: 80%\n', encoding='utf8')
    try:
        frame, _ = epoch_metrics.parse_training_log(path)
    except ValueError:
        return
    assert frame['acc'].isna().all()


@pytest.mark.parametrize('validation', [
    '[Epoch 1] Validation loss: 0.3, Accuracy: 1/2 (50%)\n',
    'Validation loss: 0.3, Accuracy: 1/2 (50%)\nValidation loss: 0.9, Accuracy: 0/2 (0%)\n',
])
def test_ingestor_must_not_silently_assign_wrong_or_conflicting_validation(tmp_path, validation):
    path = tmp_path/'train.txt'
    path.write_text('configuration: {}\n[Epoch 0] Train Loss: 1\n'+validation+'Elapsed time: 2 sec\n', encoding='utf8')
    try:
        rows = li.parse_log_file(path)
    except ValueError:
        return
    assert not rows or rows[0]['val_loss'] is None or rows[0].get('validation_error')


def test_family_label_cannot_certify_model_level_minima(tmp_path):
    path = tmp_path/'family.csv'
    path.write_text('model,0,90,180\nVGG19-linearpolar,0.8,0.6,0.9\n', encoding='utf8')
    try:
        _, _, _, worst, sd, _ = angular_csv.report(path,90)
    except ValueError:
        return
    assert np.isnan(worst) and np.isnan(sd)


def test_heatmap_must_not_merge_disjoint_runs(tmp_path):
    root = tmp_path/'logs'/'test'
    root.mkdir(parents=True)
    for prefix, test, n in [('GTSRB-custom','rotated-30',1),('GTSRB-alternate','rotated-60',2)]:
        model=f'{prefix}-vgg19-logpolar_rotated-0'
        (root/f'{model}_test_on_{test}.txt').write_text(f'Test loss: 0.1, Accuracy: {n}/2 ({n*50}%)\n',encoding='utf8')
    try:
        learning_matrix.process_dataset('GTSRB',tmp_path/'logs',tmp_path/'out')
    except ValueError:
        return
    assert not (tmp_path/'out'/'GTSRB'/'accuracy_matrix_vgg19_logpolar.csv').exists(), 'Merged two different runs into a complete row'
