"""Collect explicit quality evidence; missing tools and failures never count as passes.

Runs no installers or automatic fixes. Audit a separate runtime with --runtime-python.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = r'''
import importlib.metadata as m,json,sys
print(json.dumps({'python':sys.version,'isolated_venv':sys.prefix != sys.base_prefix,'packages':sorted(
    [{'name':d.metadata['Name'],'version':d.version} for d in m.distributions()],
    key=lambda d:d['name'].lower())}))
'''
OWN = 'rotated-datasets-evaluation-pipeline'
# Explicit correctness rules: E4 and E7 also include formatting conventions.
# Keep the entire extended lint report separate and visible.
REQUIRED_RUFF = 'E9,E711,E712,E713,E714,E721,E722,F63,F7,F82,F811,F402,B023,S110'


def canonical(name):
    return re.sub(r'[-_.]+', '-', name).lower()


def runtime_requirements(inventory):
    """Use exactly installed versions; exclude only the local unpublished project."""
    result = {}
    excluded = []
    for item in inventory['packages']:
        name, version = item['name'], item['version']
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name) or not re.fullmatch(r'[A-Za-z0-9.!+_-]+', version):
            raise ValueError(f'Unsupported distribution metadata: {name!r} {version!r}')
        key = canonical(name)
        if key == OWN:
            excluded.append(item)
            continue
        if key in result:
            raise ValueError(f'Duplicate runtime distribution: {name}')
        result[key] = version
    if not result or len(excluded) != 1:
        raise ValueError('Expected exactly one installed local project and nonempty dependency inventory')
    return ''.join(f'{name}=={version}\n' for name,version in sorted(result.items())), excluded


def commands(requirements):
    return {
        'hypothesis': ('hypothesis', ['pytest','-q','tests/quality_hypothesis.py']),
        'ruff': ('ruff', ['ruff','check','src','tests','tools','main.py','--select',
                          REQUIRED_RUFF,'--output-format','json']),
        'ruff_extended': ('ruff', ['ruff','check','src','tests','tools','main.py','--output-format','json']),
        'mypy': ('mypy', ['mypy','--check-untyped-defs','--follow-imports=silent','--ignore-missing-imports',
                         'src/analysis/matrix_domain.py','src/analysis/rotation_metrics.py',
                         'src/application/config.py','src/utils/path_safety.py']),
        'radon': ('radon', ['radon','cc','-j','src','main.py']),
        'bandit': ('bandit', ['bandit','-q','-r','src','-f','json']),
        'pip-audit': ('pip-audit', ['pip_audit','--strict','--no-deps','--disable-pip','-r',str(requirements),'-f','json']),
    }


def verdict(name, code, stdout, expected_pins=None):
    """Never interpret command failure or incomplete structured output as clean."""
    if name == 'ruff_extended' and code in (0, 1):
        try:
            data = json.loads(stdout)
            if not isinstance(data, list) or not all(isinstance(item, dict) and item.get('code') for item in data):
                return 'invalid_report'
            if (code == 0) != (not data):
                return 'invalid_report'
            return 'informational_findings' if data else 'informational'
        except (ValueError, TypeError):
            return 'invalid_report'
    if code != 0:
        return 'nonzero_review_required'
    if name in ('ruff','radon','bandit','pip-audit'):
        try:
            data = json.loads(stdout)
            if name == 'ruff':
                return 'pass' if data == [] else 'review_required'
            if name == 'radon':
                return 'informational' if isinstance(data,dict) and data and not any(
                    isinstance(v,dict) and 'error' in v for v in data.values()) else 'invalid_report'
            if name == 'bandit':
                return 'pass' if isinstance(data['results'],list) and not data['results'] and data['errors'] == [] else 'review_required'
            dependencies = data['dependencies']
            if not dependencies or not isinstance(dependencies,list):
                return 'invalid_report'
            if not all('skip_reason' not in p and p['vulns'] == [] for p in dependencies):
                return 'review_required'
            observed = {canonical(p['name']): p['version'] for p in dependencies}
            if len(observed) != len(dependencies) or (expected_pins is not None and observed != expected_pins):
                return 'incomplete_inventory'
            return 'pass'
        except (ValueError, KeyError, TypeError, AttributeError):
            return 'invalid_report'
    return 'pass'


def run_check(name, distribution, args, out, timeout, expected_pins=None):
    try:
        version = md.version(distribution)
    except md.PackageNotFoundError:
        return {'status':'unavailable', 'distribution':distribution}
    # Radon has a console entry point; use its actual installed entry point rather
    # than assuming every third-party tool supports python -m.
    if name == 'radon':
        entries = [e for e in md.distribution(distribution).entry_points if e.group=='console_scripts' and e.name=='radon']
        if len(entries) != 1:
            return {'status':'unavailable_entrypoint','version':version}
        command = [sys.executable,'-c','import importlib.metadata as m; raise SystemExit(next(e for e in m.distribution("radon").entry_points if e.group=="console_scripts" and e.name=="radon").load()())',*args[1:]]
    else:
        command = [sys.executable,'-m',*args]
    started = time.monotonic()
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONUTF8='1')
    env.pop('PYTHONPATH',None); env.pop('PYTHONHOME',None)
    try:
        proc = subprocess.run(command,cwd=ROOT,env=env,capture_output=True,timeout=timeout)
        stdout,stderr = proc.stdout,proc.stderr
        status = verdict(name,proc.returncode,stdout,expected_pins)
        code = proc.returncode
    except subprocess.TimeoutExpired as exc:
        stdout,stderr = exc.stdout or b'',exc.stderr or b''
        status,code = 'timeout',None
    except OSError as exc:
        stdout,stderr = b'',str(exc).encode('utf8')
        status,code = 'execution_error',None
    (out/f'{name}.stdout').write_bytes(stdout)
    (out/f'{name}.stderr').write_bytes(stderr)
    return {'status':status,'version':version,'command':command,'returncode':code,
            'seconds':round(time.monotonic()-started,3)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--runtime-python',required=True,type=Path)
    p.add_argument('--timeout',type=int,default=300)
    a = p.parse_args(argv)
    if a.timeout <= 0:
        p.error('Positive timeout required')
    out = a.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    runtime = a.runtime_python.absolute()
    report = {'schema':1,'scope':'external quality tools; not a security certification',
              'lint_policy':'Ruff correctness rules required; extended lint report advisory, not a clean result',
              'required_ruff_select':REQUIRED_RUFF,
              'source_sha256':{f.relative_to(ROOT).as_posix():hashlib.sha256(f.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
                               for f in sorted((ROOT/'src').rglob('*.py'))},'checks':{}}
    requirements = out/'runtime-requirements.txt'
    try:
        proc = subprocess.run([str(runtime),'-I','-c',INVENTORY],cwd=out,capture_output=True,check=True,timeout=60)
        inventory = json.loads(proc.stdout)
        (out/'runtime-inventory.json').write_text(json.dumps(inventory,indent=2)+'\n',encoding='utf8')
        if inventory['isolated_venv'] is not True:
            raise ValueError('Audit a dedicated runtime virtual environment')
        pins, excluded = runtime_requirements(inventory)
        check = subprocess.run([str(runtime),'-I','-m','pip','check'],cwd=out,capture_output=True,timeout=60)
        (out/'runtime-pip-check.stdout').write_bytes(check.stdout)
        (out/'runtime-pip-check.stderr').write_bytes(check.stderr)
        if check.returncode != 0:
            raise ValueError('Runtime pip check failed; inspect runtime-pip-check output')
        requirements.write_text(pins,encoding='utf8')
        report['runtime_inventory'] = {'status':'pass','excluded_local_project':excluded,'pinned_distributions':len(pins.splitlines())}
    except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError) as exc:
        report['runtime_inventory'] = {'status':'error','detail':str(exc)}
    for name,(distribution,args) in commands(requirements).items():
        if name == 'pip-audit' and not requirements.is_file():
            result = {'status':'blocked_by_runtime_inventory'}
        else:
            expected = dict(line.split('==',1) for line in requirements.read_text(encoding='utf8').splitlines()) if name=='pip-audit' else None
            result = run_check(name,distribution,args,out,a.timeout,expected)
        report['checks'][name] = result
        print(f'{name}: {result["status"]}',flush=True)
    report['all_required_pass'] = report['runtime_inventory']['status']=='pass' and all(
        result['status'] in ({'informational','informational_findings'} if name=='ruff_extended' else
                             {'informational'} if name=='radon' else {'pass'})
        for name,result in report['checks'].items())
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    return 0 if report['all_required_pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
