"""One local release-validation run; never changes Git or an existing environment.

Uses the configured Python package index for dependencies, not for publishing.
The output directory must be new and outside the checkout and input trees.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import venv

ROOT = Path(__file__).resolve().parents[1]
VERSION = '7.0.0rc1'
PIP_VERSION = '26.3.1'


def check_destination(out: Path, inputs: tuple[Path, ...]) -> Path:
    out = out.resolve()
    if out.exists() or any(out.is_relative_to(p.resolve()) or p.resolve().is_relative_to(out) for p in inputs):
        raise ValueError('Choose a new output directory disjoint from checkout, source and reference')
    return out


def interpreter(folder: Path) -> Path:
    return folder / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def all_pass(steps: dict) -> bool:
    required = {'build_environment', 'build_frontend', 'build', 'runtime_environment', 'runtime_install', 'runtime_check',
                'quality_install', 'quality_check', 'tests', 'coverage_report', 'coverage_json',
                'mutations', 'package_validation', 'external_audit', 'historical_reproduction', 'regression', 'coverage_gate'}
    return required <= set(steps) and all(steps[k].get('status') == 'pass' for k in required)


def validate(raw: Path, reference: Path, out: Path, jobs: int) -> int:
    raw, reference = raw.resolve(), reference.resolve()
    if not raw.is_dir() or not (reference / 'MANIFEST.json').is_file():
        raise ValueError('Missing raw archive or reference publication')
    out = check_destination(out, (ROOT, raw, reference))
    out.mkdir(parents=True, exist_ok=False)
    logs = out / 'logs'
    logs.mkdir()
    steps = {}
    result = {'schema': 1, 'candidate_version': VERSION, 'steps': steps,
              'full_mutmut': 'not run; curated mutation gate is separate'}
    env = {k: v for k, v in os.environ.items()
           if k not in ('PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV') and not k.startswith('RDEP_')}
    env.update(MPLBACKEND='Agg', PYTHONUTF8='1', PIP_DISABLE_PIP_VERSION_CHECK='1',
               PYTHONNOUSERSITE='1')

    def run(name, *args, cwd=ROOT, required=True):
        command = [str(x) for x in args]
        print(f'[{name}] running; log: {logs / (name + ".log")}', flush=True)
        start = time.monotonic()
        with (logs / (name + '.log')).open('wb') as stream:
            proc = subprocess.run(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT)
        steps[name] = {'status': 'pass' if proc.returncode == 0 else 'failed',
                       'returncode': proc.returncode, 'seconds': round(time.monotonic()-start, 3),
                       'command': command}
        print(f'[{name}] {steps[name]["status"]}', flush=True)
        if required and proc.returncode:
            raise RuntimeError(f'{name} failed; see {logs / (name + ".log")}')
        return proc.returncode == 0

    def new_env(name, folder):
        venv.EnvBuilder(with_pip=True).create(folder)
        python = interpreter(folder)
        run(name, python, '-m', 'pip', 'install', f'pip=={PIP_VERSION}')
        return python

    try:
        quality = new_env('build_environment', out / 'quality')
        run('build_frontend', quality, '-m', 'pip', 'install', 'build>=1.2,<2')
        dist = out / 'dist'
        run('build', quality, '-m', 'build', '--outdir', dist)
        wheel = dist / f'rotated_datasets_evaluation_pipeline-{VERSION}-py3-none-any.whl'
        sdist = dist / f'rotated_datasets_evaluation_pipeline-{VERSION}.tar.gz'
        if not wheel.is_file() or not sdist.is_file():
            raise RuntimeError('Expected candidate distribution files not produced')
        runtime = new_env('runtime_environment', out / 'runtime')
        pins = ROOT / 'requirements.txt'
        run('runtime_install', runtime, '-m', 'pip', 'install', '-c', pins, wheel)
        run('runtime_check', runtime, '-m', 'pip', 'check')
        run('quality_install', quality, '-m', 'pip', 'install', '-c', pins, f'{wheel}[quality,test]')
        run('quality_check', quality, '-m', 'pip', 'check')
        # Continue independent checks after a failed test/audit so one run collects all evidence.
        cov = out / 'coverage.data'
        env['COVERAGE_FILE'] = str(cov)
        if run('tests', quality, '-m', 'coverage', 'run', '--branch', '--rcfile=.coveragerc.full',
               '-m', 'pytest', '-q', '-rs', required=False):
            run('coverage_report', quality, '-m', 'coverage', 'report', '--rcfile=.coveragerc.full',
                '--include=src/*,main.py', '-m', required=False)
            run('coverage_json', quality, '-m', 'coverage', 'json', '--rcfile=.coveragerc.full',
                '--include=src/*,main.py', '-o', out/'coverage.json', required=False)
            if steps['coverage_json']['status'] == 'pass':
                totals = json.loads((out/'coverage.json').read_text(encoding='utf8'))['totals']
                statement = 100 * totals['covered_lines'] / totals['num_statements']
                branch = 100 * totals['covered_branches'] / totals['num_branches']
                steps['coverage_gate'] = {'status': 'pass' if statement >= 80 and branch >= 75 else 'failed',
                                          'statement_percent': statement, 'branch_percent': branch}
        env.pop('COVERAGE_FILE', None)
        run('mutations', quality, 'tools/quality_mutations.py', '--out', out/'mutations.json', '--jobs', jobs, required=False)
        run('package_validation', quality, 'tools/check_distribution.py', '--wheel', wheel, '--sdist', sdist,
            '--python', runtime, '--publication', reference, '--synthetic', '--out', out/'packaging.json', required=False)
        run('external_audit', quality, 'tools/audit_quality.py', '--runtime-python', runtime,
            '--out', out/'audit', required=False)
        publication = out / 'publication'
        if run('historical_reproduction', runtime, '-I', '-m', 'src', 'publication-run', '--root', raw,
               '--out', publication, cwd=out, required=False):
            run('regression', quality, 'tools/compare_publications.py', '--reference', reference,
                '--candidate', publication, '--out', out/'regression.json', '--require-figures', '--allow-png-reencoding', required=False)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        result['error'] = str(exc)
        print(str(exc), file=sys.stderr, flush=True)
    finally:
        result['all_required_pass'] = all_pass(steps) and 'error' not in result
        (out/'release-summary.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    return 0 if result['all_required_pass'] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--reference', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--jobs', default=4, type=int)
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error('jobs must be positive')
    try:
        return validate(args.root, args.reference, args.out, args.jobs)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    raise SystemExit(main())
