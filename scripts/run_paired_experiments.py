#!/usr/bin/env python3
"""Five fixed HM3D episodes, serial variants, optional controlled miss injection."""
import argparse
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--miss-rates', nargs='+', type=float, default=[0.0])
    p.add_argument('--label', required=True)
    args = p.parse_args()
    gate = ROOT / 'results/phase2_shadow/gate.json'
    if not gate.exists():gate=ROOT/'results/fixtures/frontier_gate.json'
    if not gate.exists() or json.loads(gate.read_text()).get('phase2_shadow_gate') != 'PASS':
        raise SystemExit('Run and inspect shadow ranking gate before starting active experiments')
    suite = ROOT / 'results/comparison' / args.label
    if suite.exists(): raise SystemExit('Suite already exists; choose a new --label')
    suite.mkdir(parents=True)
    status = []
    for rate in args.miss_rates:
        if not 0 <= rate <= 1: raise ValueError('miss rate')
        dirs = {}
        for mode in ('baseline', 'shadow', 'active'):
            phase = {'baseline': 'phase0_baseline', 'shadow': 'phase2_shadow', 'active': 'phase2_active'}[mode]
            out = ROOT / 'results' / phase / f'{args.label}_miss{rate:.1f}'
            dirs[mode] = out
            env = {
                **os.environ, 'BAMOS_MODE': mode,
                'BAMOS_MISS_RATE': str(rate),
                'BAMOS_OUTPUT': str(out),
                'BAMOS_SEED': '100'
            }
            env['BAMOS_CONFIG'] = str(ROOT / 'config/bamos' / ('active.json' if mode == 'active' else 'shadow.json'))
            if mode == 'baseline':
                env.pop('BAMOS_CONFIG', None)
            script = 'run_baseline.sh' if mode == 'baseline' else f'run_bamos_{mode}.sh'
            command = [
                str(ROOT / 'scripts' / script), f'habitat.dataset.data_path={ROOT}/results/fixtures/hm3d_five.json.gz',
                'habitat_baselines.test_episode_count=5'
            ]
            print(f'START {mode} miss={rate} -> {out}', flush=True)
            with (suite / f'{mode}_miss{rate:.1f}.log').open('w') as log:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            record = {'mode': mode, 'miss_rate': rate, 'exit_code': result.returncode, 'output': str(out)}
            status.append(record)
            (suite / 'run_status.json').write_text(json.dumps(status, indent=2))
            print(f'END {mode} miss={rate}: {result.returncode}', flush=True)
            if result.returncode: raise SystemExit(f'Failed run: {out}; partial logs preserved')
        command = [
            env.get('VLFM_PYTHON', '/home/carl/miniforge3/envs/vlfm/bin/python'),
            str(ROOT / 'scripts/compare_bamos_results.py')
        ]
        for mode, out in dirs.items():
            command += ['--' + mode, str(out)]
        command += ['--output', str(suite / f'miss{rate:.1f}')]
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == '__main__': main()
