"""Measure publication verification or reproduction in isolated fresh processes.

No dependency on optional profilers. The reported I/O counters are platform
specific, not physical disk throughput. No cold-cache claim is made.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time


def resources():
    """Peak process RSS (bytes); optional cumulative process I/O counters."""
    if sys.platform == 'win32':
        import ctypes as c
        from ctypes import wintypes as w
        class Memory(c.Structure):
            _fields_ = [('cb', w.DWORD), ('PageFaultCount', w.DWORD)] + [
                (name, c.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
                'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
        class IO(c.Structure):
            _fields_ = [(name, c.c_ulonglong) for name in ('ReadOperationCount',
                'WriteOperationCount', 'OtherOperationCount', 'ReadTransferCount',
                'WriteTransferCount', 'OtherTransferCount')]
        kernel = c.WinDLL('kernel32', use_last_error=True)
        kernel.GetCurrentProcess.restype = w.HANDLE
        handle = kernel.GetCurrentProcess()
        memory = Memory(); memory.cb = c.sizeof(memory)
        get_memory = c.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
        get_memory.argtypes = [w.HANDLE, c.POINTER(Memory), w.DWORD]
        get_memory.restype = w.BOOL
        io = IO()
        kernel.GetProcessIoCounters.argtypes = [w.HANDLE, c.POINTER(IO)]
        kernel.GetProcessIoCounters.restype = w.BOOL
        return {'peak_rss_bytes': int(memory.PeakWorkingSetSize) if get_memory(handle, c.byref(memory), memory.cb) else None,
                'io': {'read_transfer_bytes': int(io.ReadTransferCount), 'write_transfer_bytes': int(io.WriteTransferCount)}
                if kernel.GetProcessIoCounters(handle, c.byref(io)) else {}}
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {'peak_rss_bytes': int(peak * (1 if sys.platform == 'darwin' else 1024)), 'io': {}}
    if sys.platform.startswith('linux'):
        try:
            pairs = dict(line.split(':', 1) for line in Path('/proc/self/io').read_text().splitlines())
            result['io'] = {key: int(pairs[key]) for key in ('rchar', 'wchar', 'read_bytes', 'write_bytes')}
        except (OSError, KeyError, ValueError):
            pass
    return result


def worker(args):
    sys.path.insert(0, str(args.repo.resolve()))
    from src.scripts.reproduce_publication import reproduce, verify_publication
    from src.analysis.provenance import environment, derivation_fingerprint
    with redirect_stdout(sys.stderr):
        fingerprint = derivation_fingerprint()
        env = environment()
        initial = resources()
        start_cpu, start_wall = time.process_time(), time.perf_counter()
        if args.mode == 'verify':
            record = verify_publication(args.publication)
            count = len(record['files'])
        else:
            result = reproduce(args.root, args.destination, args.expected_panel, datasets=args.datasets)
            record = json.loads((result/'MANIFEST.json').read_text(encoding='utf8'))
            count = len(record['files'])
        wall, cpu = time.perf_counter()-start_wall, time.process_time()-start_cpu
        final = resources()
    return {'wall_seconds': wall, 'cpu_seconds': cpu, 'peak_rss_bytes': final['peak_rss_bytes'],
            'io_delta': {k: v-initial['io'][k] for k,v in final['io'].items() if k in initial['io']},
            'artifacts': count, 'derivation': fingerprint, 'environment': env}


def summarize(samples):
    result = {}
    for key in ('wall_seconds', 'cpu_seconds', 'peak_rss_bytes'):
        values = [s[key] for s in samples if s[key] is not None]
        result[key] = {'median': statistics.median(values), 'min': min(values), 'max': max(values)} if values else None
    keys = set.intersection(*(set(s['io_delta']) for s in samples))
    result['io_delta_median'] = {k: statistics.median(s['io_delta'][k] for s in samples) for k in sorted(keys)}
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--mode', choices=['verify','reproduce'], required=True)
    p.add_argument('--publication', type=Path)
    p.add_argument('--root', type=Path)
    p.add_argument('--expected-panel', type=Path)
    p.add_argument('--datasets', nargs='+', default=['MNIST','LEGO','GTSRB','GTSRB_RGB'])
    p.add_argument('--out', type=Path)
    p.add_argument('--scratch', type=Path, help='Parent of automatically removed reproduction output directories')
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--destination', type=Path, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if not (args.repo/'src/scripts/reproduce_publication.py').is_file():
        p.error('Invalid source checkout')
    if args.mode == 'verify' and (not args.publication or not args.publication.is_dir()):
        p.error('Verification requires --publication')
    if args.mode == 'reproduce' and (not args.root or not args.root.is_dir() or not args.expected_panel or not args.expected_panel.is_file()):
        p.error('Reproduction requires --root and --expected-panel')
    if args.worker:
        if args.mode == 'reproduce' and not args.destination:
            p.error('Missing worker destination')
        print(json.dumps(worker(args), allow_nan=False))
        return 0
    if not args.out or args.out.exists() or not 1 <= args.repeats <= 30:
        p.error('Choose a new --out and 1..30 repeats')
    protected = [x.resolve() for x in (args.publication, args.root) if x]
    if any(args.out.resolve().is_relative_to(x) for x in protected):
        p.error('Write benchmark results outside input directories')
    if args.scratch and (not args.scratch.is_dir() or any(args.scratch.resolve().is_relative_to(x) for x in protected)):
        p.error('Scratch must be an existing directory outside inputs')
    cmd = [sys.executable, str(Path(__file__).resolve()), '--worker', '--repo', str(args.repo.resolve()), '--mode', args.mode]
    if args.mode == 'verify':
        cmd += ['--publication', str(args.publication.resolve())]
    else:
        cmd += ['--root', str(args.root.resolve()), '--expected-panel', str(args.expected_panel.resolve()), '--datasets', *args.datasets]
    samples = []
    for i in range(args.repeats):
        with tempfile.TemporaryDirectory(prefix='rdep-benchmark-', dir=args.scratch) as tmp:
            if any(Path(tmp).resolve().is_relative_to(x) for x in protected):
                raise ValueError('Temporary directory inside protected input')
            run = cmd + (['--destination', str(Path(tmp)/'publication')] if args.mode == 'reproduce' else [])
            start = time.perf_counter()
            proc = subprocess.run(run, check=True, stdout=subprocess.PIPE, text=True, encoding='utf8',
                                  env={**os.environ,'MPLBACKEND':'Agg','PYTHONUTF8':'1'})
            sample = json.loads(proc.stdout)
            sample['process_wall_seconds'] = time.perf_counter()-start
            samples.append(sample)
            print(f"{i+1}/{args.repeats}: {sample['wall_seconds']:.3f}s", file=sys.stderr)
    if len({s['derivation'] for s in samples}) != 1 or len({s['artifacts'] for s in samples}) != 1:
        raise ValueError('Benchmark source or artifact count changed between repeats')
    report = {'schema':1, 'mode':args.mode, 'repo':str(args.repo.resolve()),
              'input':str((args.publication if args.mode=='verify' else args.root).resolve()),
              'expected_panel':str(args.expected_panel.resolve()) if args.expected_panel else None,
              'datasets':args.datasets if args.mode=='reproduce' else None,
              'cache_policy':'fresh processes; OS filesystem cache not flushed; first run retained',
              'peak_rss_scope':'whole child process including imports, not subprocess descendants',
              'io_scope':'process counters, platform-specific; not physical disk throughput',
              'host':{'platform':platform.platform(),'machine':platform.machine(),'logical_cpus':os.cpu_count()},
              'samples':samples,'summary':summarize(samples)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x',encoding='utf8') as stream:
        json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(report['summary'],indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
