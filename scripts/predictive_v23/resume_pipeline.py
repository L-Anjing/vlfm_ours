"""Resume only the 30 failed multi-instance jobs, then evaluation/analysis/video."""
import json, subprocess, time, threading, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / 'results/predictive_v23'
BASE = ROOT / 'runtime/predictive_v23/formal'
BASE.mkdir(exist_ok=True, parents=True)
(BASE / 'logs').mkdir(exist_ok=True)
state_path = DEST / 'progress.json'
state = json.loads(state_path.read_text())
lock = threading.Lock()
missing_tasks = [2, 5, 8, 11, 14, 17]
methods = ['C', 'E', 'F', 'G', 'H']
jobs = [('multi', g, i) for g in methods for i in missing_tasks]


def save():
    with lock:
        p = DEST / 'progress.json'
        tmp = p.with_suffix('.tmp')
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(p)
        # Also keep a resume-specific status snapshot for monitoring.
        (DEST / 'resume_status.json').write_text(json.dumps({
            'updated': time.time(),
            'jobs': {f'{m}_{g}_{i}': state.get(f'{m}_{g}_{i}')
                     for m, g, i in jobs},
        }, indent=2))


def run(job):
    mode, g, i = job
    key = f'{mode}_{g}_{i}'
    prev = state.get(key)
    if isinstance(prev, dict) and prev.get('status') == 'completed':
        path = Path(prev.get('path', ''))
        if (path / 'COMPLETE').exists():
            print('SKIP completed', key, flush=True)
            return
    out = BASE / key
    # Remove only the failed/partial attempt directory for this pending job.
    if out.exists() and not (out / 'COMPLETE').exists():
        import shutil
        shutil.rmtree(out)
    for attempt in range(2):
        work = out if attempt == 0 else BASE / f'{key}_resume_{attempt}_{int(time.time())}'
        state[key] = {'status': 'running', 'path': str(work), 'attempt': attempt}
        save()
        log = BASE / 'logs' / f'resume_{key}_{attempt}.log'
        with log.open('w') as f:
            rc = subprocess.call(
                ['bash', 'scripts/run_predictive_v23.sh', 'run.py', mode, g,
                 str(i), str(work), '500'], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        if rc == 0 and (work / 'COMPLETE').exists():
            state[key] = {'status': 'completed', 'path': str(work), 'resumed': True}
            save()
            print('DONE', key, str(work), flush=True)
            return
        state[key] = {'status': 'error', 'path': str(work), 'returncode': rc,
                      'resumed': True}
        save()
        print('ERROR', key, rc, flush=True)


if __name__ == '__main__':
    print('RESUME start pending', len(jobs), flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, jobs))
    print('RESUME experiments finished', flush=True)
    # Offline evaluation, paired mechanism analysis, and video export.
    for cmd in [
        ['bash', 'scripts/run_predictive_v23.sh', 'post_resume.py'],
        ['bash', 'scripts/run_predictive_v23.sh', 'analyze.py'],
        ['bash', 'scripts/run_predictive_v23.sh', 'export_videos.py'],
    ]:
        print('RUN', ' '.join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, check=False)
    (DEST / 'RESUME_FINAL_STATUS.json').write_text(json.dumps({
        'finished': time.time(),
        'jobs': {f'{m}_{g}_{i}': state.get(f'{m}_{g}_{i}') for m, g, i in jobs},
    }, indent=2))
    print('RESUME all done', flush=True)
