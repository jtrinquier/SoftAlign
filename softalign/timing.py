"""One immutable timing record per attempt; no queue time or implicit cache claims."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import uuid


def capture(args):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=15)
        return dict(command=args, returncode=p.returncode, stdout=p.stdout, stderr=p.stderr)
    except (OSError, subprocess.TimeoutExpired) as e:
        return dict(command=args, unavailable=str(e))


def hardware():
    return dict(hostname=platform.node(), architecture=platform.machine(),
                cpu=capture(['lscpu', '--json']),
                gpu=capture(['nvidia-smi', '--query-gpu=name,uuid,driver_version,memory.total',
                             '--format=csv,noheader']),
                affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
                allocation={k: os.environ.get(k) for k in (
                    'SLURM_JOB_ID', 'SLURM_ARRAY_JOB_ID', 'SLURM_ARRAY_TASK_ID',
                    'SLURM_JOB_NODELIST', 'SLURM_CPUS_PER_TASK', 'SLURM_GPUS_ON_NODE',
                    'SLURM_RESTART_COUNT', 'CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS',
                    'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')},
                python=platform.python_version())


@contextmanager
def phase(root, name, metadata=None):
    folder = Path(root) / 'timings'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (name + '_' + uuid.uuid4().hex + '.json')
    record = dict(stage=name, status='running', metadata=metadata or {}, hardware=hardware(),
                  started_utc=datetime.now(timezone.utc).isoformat(),
                  note='Elapsed wall time inside allocation; queue excluded. Includes Python/I/O/JIT unless stated. OS page cache uncontrolled.')
    def save():
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
        tmp.replace(path)
    save()
    start = time.monotonic()
    try:
        yield record
        record['status'] = 'complete'
    except BaseException as e:
        record.update(status='failed', error=repr(e))
        raise
    finally:
        record.update(wall_seconds=time.monotonic() - start,
                      ended_utc=datetime.now(timezone.utc).isoformat())
        save()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--stage', required=True)
    ap.add_argument('command', nargs=argparse.REMAINDER)
    a = ap.parse_args()
    command = a.command[1:] if a.command[:1] == ['--'] else a.command
    if not command:
        ap.error('command required')
    with phase(a.root, a.stage, {'command': command}) as record:
        p = subprocess.run(command)
        record['returncode'] = p.returncode
        if p.returncode:
            raise SystemExit(p.returncode)
