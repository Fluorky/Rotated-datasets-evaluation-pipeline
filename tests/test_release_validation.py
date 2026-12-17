"""Offline contracts for the local V7 release driver and dependency profile."""
import runpy
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = runpy.run_path(str(ROOT/'tools/validate_release.py'))


def test_release_dependency_profiles_preserve_legacy_pins():
    def pins(name):
        return dict(line.split('==', 1) for line in (ROOT/name).read_text().splitlines())
    old, candidate = pins('requirements-historical.txt'), pins('requirements.txt')
    assert old['pillow'] == '11.2.1' and old['fonttools'] == '4.57.0'
    assert candidate['pillow'] == '13.0.0' and candidate['fonttools'] == '4.60.2'
    assert {k for k in old if old[k] != candidate[k]} == {'pillow', 'fonttools'}
    meta = tomllib.loads((ROOT/'pyproject.toml').read_text())
    assert 'pillow>=13.0.0,<14' in meta['project']['dependencies']
    assert 'fonttools>=4.60.2,<5' in meta['project']['dependencies']


def test_release_destination_is_new_and_disjoint(tmp_path):
    source = tmp_path/'source'; source.mkdir()
    reference = tmp_path/'reference'; reference.mkdir()
    out = tmp_path/'fresh'
    assert TOOL['check_destination'](out, (source, reference)) == out.resolve()
    for path in (source, source/'nested', reference/'nested', tmp_path):
        with pytest.raises(ValueError):
            TOOL['check_destination'](path, (source, reference))
    out.mkdir()
    with pytest.raises(ValueError):
        TOOL['check_destination'](out, (source, reference))


def test_release_gate_never_accepts_missing_or_failed_steps():
    steps = {k: {'status': 'pass'} for k in ('build_environment', 'build_frontend', 'build', 'runtime_environment', 'runtime_install',
             'runtime_check', 'quality_install', 'quality_check', 'tests', 'coverage_report', 'coverage_json',
             'mutations', 'package_validation', 'external_audit', 'historical_reproduction', 'regression', 'coverage_gate')}
    assert TOOL['all_pass'](steps)
    steps['external_audit']['status'] = 'failed'
    assert not TOOL['all_pass'](steps)
    steps['external_audit']['status'] = 'pass'
    del steps['regression']
    assert not TOOL['all_pass'](steps)


def test_build_frontend_is_required():
    steps = {k: {'status': 'pass'} for k in ('build_environment', 'build', 'runtime_environment', 'runtime_install',
             'runtime_check', 'quality_install', 'quality_check', 'tests', 'coverage_report', 'coverage_json',
             'mutations', 'package_validation', 'external_audit', 'historical_reproduction', 'regression', 'coverage_gate')}
    assert not TOOL['all_pass'](steps)
