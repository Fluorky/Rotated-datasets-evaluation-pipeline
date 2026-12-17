"""Scientific checks independent of the historical publication scores."""
import numpy as np
import pytest
from src.analysis import matrix_analyzer as ma
from src.analysis.geometry import load_matrix
from src.scripts import plot_delta_log_minus_linear as plot


def test_recall_is_not_precision():
    cm = np.array([[9, 1, 0], [3, 1, 0], [0, 0, 0]])
    np.testing.assert_allclose(ma._per_class_acc_from_cm(cm), [.9, .25, np.nan])
    assert ma._macro_acc_from_cm(cm) == pytest.approx(.575)
    assert ma._macro_acc_from_cm(cm.T) == pytest.approx(.625)
    assert ma._micro_acc_from_cm(cm) == ma._micro_acc_from_cm(cm.T)
    assert ma._macro_acc_from_cm(cm) != ma._micro_acc_from_cm(cm)


@pytest.mark.parametrize('bad', ['test/train', '', 'unknown'])
def test_unknown_axes(tmp_path, bad):
    path = tmp_path / 'matrix.csv'
    path.write_text(f'{bad},rotated-0\nrotated-330,.9')
    with pytest.raises(ValueError, match='axis'):
        load_matrix(path)


@pytest.mark.parametrize('shape', [2, 3])
def test_per_class_cohort(tmp_path, monkeypatch, shape):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ma, '_export_per_class_matrix', lambda **kwargs: None)
    root = tmp_path / 'cm'
    for i, size in enumerate([2, shape]):
        model = 'mnist-custom-vgg19-linearpolar_rotated-' + str(0 if shape == 2 else i)
        case = ['rotated-0', 'rotated-0_test_on_rotated-0'][i] if shape == 2 else 'rotated-0'
        folder = root / model / case
        folder.mkdir(parents=True)
        np.save(folder / 'confusion_matrix.npy', np.eye(size))
    with pytest.raises(ValueError, match='Duplicate|Inconsistent'):
        ma.export_per_class_vs_angle(str(root), 'MNIST')


@pytest.mark.parametrize('field', ['dataset', 'metric', 'protocol', 'population', 'unit', 'aggregation'])
def test_summary_scope(field):
    row = dict(dataset='MNIST', metric='micro', protocol='historical_midpoint',
               population='panel-A', unit='fraction', aggregation='mean_of_model_metrics',
               family='VGG19-linear', avg=.5)
    other = dict(row, family='VGG19-log')
    plot.validate_summary([row, other], 'MNIST')
    other[field] = 'wrong'
    with pytest.raises(ValueError):
        plot.validate_summary([row, other], 'MNIST')
