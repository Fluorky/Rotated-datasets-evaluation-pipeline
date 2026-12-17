import json
from pathlib import Path
import runpy
import pytest

TOOL = runpy.run_path(str(Path(__file__).resolve().parents[1]/'tools/audit_quality.py'))


def test_exact_inventory_and_local_exclusion():
    pins,excluded = TOOL['runtime_requirements']({'packages':[
        {'name':'NumPy','version':'2.0.2'}, {'name':'rotated_datasets_evaluation_pipeline','version':'6.6.0'},
        {'name':'Pillow','version':'11.2.1'}]})
    assert pins == 'numpy==2.0.2\npillow==11.2.1\n'
    assert len(excluded)==1


@pytest.mark.parametrize('bad',[{'name':'bad\nname','version':'1'}, {'name':'ok','version':'1\n-r evil'}, {'name':'numpy','version':'2'}])
def test_runtime_invalid_or_duplicate_metadata(bad):
    with pytest.raises(ValueError):
        TOOL['runtime_requirements']({'packages':[{'name':'numpy','version':'1'},bad]})


@pytest.mark.parametrize('name,code,data,status',[
    ('ruff',0,[],'pass'),('ruff',1,[{}],'nonzero_review_required'),('ruff',0,[{}],'review_required'),
    ('bandit',0,{'results':[],'errors':[]},'pass'),('bandit',0,{'results':[],'errors':[{}]},'review_required'),
    ('pip-audit',0,{'dependencies':[{'name':'numpy','version':'2','vulns':[]}]},'pass'),
    ('pip-audit',0,{'dependencies':[{'name':'x','skip_reason':'unknown'}]},'review_required'),
    ('pip-audit',0,{'dependencies':[]},'invalid_report'),('pip-audit',1,{},'nonzero_review_required'),
    ('radon',0,{'a.py':[]},'informational'),('radon',0,{'a.py':{'error':'parse'}},'invalid_report'),
    ('bandit',0,{},'invalid_report'),('mypy',1,{},'nonzero_review_required'),
])
def test_fail_closed_tool_status(name,code,data,status):
    assert TOOL['verdict'](name,code,json.dumps(data))==status


def test_audit_cannot_pass_with_omitted_dependency():
    report = json.dumps({'dependencies':[{'name':'numpy','version':'2','vulns':[]}]})
    assert TOOL['verdict']('pip-audit',0,report,{'numpy':'2','pillow':'11'}) == 'incomplete_inventory'
    assert TOOL['verdict']('pip-audit',0,report,{'numpy':'2'}) == 'pass'


def test_inventory_requires_local_project():
    with pytest.raises(ValueError,match='exactly one'):
        TOOL['runtime_requirements']({'packages':[{'name':'pip','version':'25'}]})


@pytest.mark.parametrize('code,data,status',[
    (0, [], 'informational'),
    (1, [{'code':'I001'}], 'informational_findings'),
    (0, [{'code':'I001'}], 'invalid_report'),
    (1, [], 'invalid_report'),
    (1, {}, 'invalid_report'),
    (2, [], 'nonzero_review_required'),
])
def test_extended_lint_is_advisory_but_failures_are_not(code,data,status):
    assert TOOL['verdict']('ruff_extended',code,json.dumps(data)) == status


def test_required_lint_avoids_broad_style_prefixes():
    args = TOOL['commands'](Path('pins.txt'))['ruff'][1]
    selected = set(args[args.index('--select') + 1].split(','))
    assert not {'E4', 'E7'} & selected
    assert {'E9', 'E722', 'F63', 'F7', 'F82', 'F811', 'F402', 'B023', 'S110'} <= selected
    assert '--select' not in TOOL['commands'](Path('pins.txt'))['ruff_extended'][1]
