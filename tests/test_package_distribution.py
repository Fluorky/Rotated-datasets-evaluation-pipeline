"""Packaging contracts do not depend on network access or a build frontend."""
import hashlib
from pathlib import Path
import tomllib

import pytest
from typer.testing import CliRunner

from src import __version__
from src.cli import app
from src.resources import DEFAULT_EXPECTED, RESOURCE_ROOT, SCENARIO_NAMES, init_workspace
from src.application.config import Workspace
from src.scripts import reproduce_publication as pub
from src.analysis.inventory import load_expected

ROOT = Path(__file__).resolve().parents[1]


def test_metadata_and_entrypoint():
    p = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf8'))
    assert p['project']['name'] == 'rotated-datasets-evaluation-pipeline'
    assert p['project']['scripts'] == {'rdep': 'src.cli:app'}
    assert p['tool']['setuptools']['dynamic']['version']['attr'] == 'src.__version__'
    assert p['tool']['setuptools']['packages']['find']['include'] == ['src', 'src.*']
    assert p['project']['requires-python'] == '>=3.12,<3.14'
    deps = p['project']['dependencies']
    assert not any('kaggle' in d or 'pytest' in d for d in deps)
    assert any('kaggle' in d for d in p['project']['optional-dependencies']['download'])
    assert __version__ == '7.0.0rc1'


def test_packaged_historical_panel_matches_frozen_baseline():
    assert pub.DEFAULT_EXPECTED == DEFAULT_EXPECTED
    assert hashlib.sha256(DEFAULT_EXPECTED.read_bytes()).hexdigest() == '5dadc73ca056260dd89c408ba05866260bbf7fc6b331e69eb8cee4bbcb914f13'
    assert DEFAULT_EXPECTED.read_bytes().replace(b'\r\n', b'\n') == (ROOT / 'configs/historical_panel_v53.json').read_bytes().replace(b'\r\n', b'\n')
    for ds, expected in [('MNIST',14792), ('LEGO',14792), ('GTSRB',14792), ('GTSRB_RGB',14452)]:
        pairs, classes = load_expected(DEFAULT_EXPECTED, ds, 'publication')
        assert len(pairs) == expected and classes > 0


@pytest.mark.parametrize('name', SCENARIO_NAMES)
def test_template_mirror(name):
    assert (RESOURCE_ROOT / 'scenarios' / name).read_bytes().replace(b'\r\n', b'\n') == (ROOT / 'configs/scenarios' / name).read_bytes().replace(b'\r\n', b'\n')


def test_workspace_template_and_non_overwrite(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert (RESOURCE_ROOT / 'workspace.example.toml').read_bytes().replace(b'\r\n', b'\n') == (ROOT / 'workspace.example.toml').read_bytes().replace(b'\r\n', b'\n')
    dest = init_workspace(Path('work space'))
    assert dest == tmp_path / 'work space'
    assert (dest / 'configs/historical_panel_v53.json').read_bytes() == DEFAULT_EXPECTED.read_bytes()
    assert {p.name for p in (dest / 'configs/scenarios').iterdir()} == set(SCENARIO_NAMES)
    w = Workspace.load(config=dest / 'workspace.toml', environ={})
    assert w.root == dest and w.scenarios_dir == dest / 'configs/scenarios'
    assert not w.results_dir.exists() and not w.dataset_dir.exists()
    (dest / 'workspace.toml').write_text('my edits', encoding='utf8')
    with pytest.raises(FileExistsError):
        init_workspace(dest)
    assert (dest / 'workspace.toml').read_text(encoding='utf8') == 'my edits'


def test_workspace_rollback(tmp_path, monkeypatch):
    import src.resources as res
    monkeypatch.setattr(res, 'SCENARIO_NAMES', ('missing.json',))
    with pytest.raises(FileNotFoundError):
        res.init_workspace(tmp_path / 'work')
    assert not list(tmp_path.iterdir())


def test_cli_version_ignores_invalid_config_and_init(tmp_path, monkeypatch):
    monkeypatch.setenv('RDEP_CONFIG', str(tmp_path / 'missing.toml'))
    result = CliRunner().invoke(app, ['--version'])
    assert result.exit_code == 0 and result.output.strip() == __version__
    monkeypatch.delenv('RDEP_CONFIG')
    out = tmp_path / 'workspace'
    result = CliRunner().invoke(app, ['init-workspace', '--out', str(out)])
    assert result.exit_code == 0 and (out / 'workspace.toml').is_file()
    result = CliRunner().invoke(app, ['init-workspace', '--out', str(out)])
    assert result.exit_code == 1 and 'Error:' in result.output


def test_distribution_inventory_and_path_validation():
    import runpy
    tool = runpy.run_path(str(ROOT / 'tools/check_distribution.py'))
    files = tool['package_files'](ROOT)
    assert 'src/webapp/app.py' in files
    assert 'src/_resources/historical_panel_v53.json' in files
    assert all(n.startswith('src/') for n in files)
    for bad in ('../escape', '/absolute', 'C:/drive', 'a\\b'):
        with pytest.raises(ValueError):
            tool['safe_name'](bad)
