#!/usr/bin/env python3
"""Serial ObjectNav trials with a fixed preselected set and a mandatory shadow gate."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from compare_object_bayes_results import compare

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/bayesian_object_map'


def failure_analysis(directory,out):
    rows=[json.loads(l) for l in (directory/'episodes.jsonl').open()]
    report=[]
    for e in rows:
        modes=e.get('action_mode_counts') or {}
        if e['success']:stage='SUCCESS'
        elif e.get('stop_called'):stage='E: unsuccessful goal stop (Habitat success=0)'
        elif modes.get('navigate',0):stage='D: navigation attempted, failed/budget ended; root cause unverified'
        else:stage='UNRESOLVED: exploration/no accepted goal; true detections not verified'
        report.append(dict(scene=e['scene_id'],episode=e['episode_id'],target=e['target_category'],
            success=e['success'],stage=stage,first_reported_detection=e['first_target_detection_step'],
            first_true_detection='NOT AVAILABLE',A_B_C_truth_attribution='NOT AVAILABLE',action_modes=modes))
    out.write_text(json.dumps(report,indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--label',required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--reuse-baselines', help='Completed expanded baseline label, e.g. object_v1')
    p.add_argument('--conditions',nargs='+',default=['normal','false_positive','false_negative','mixed_error'])
    args=p.parse_args()
    suite=BASE/'comparison'/args.label
    suite.mkdir(parents=True,exist_ok=args.resume)
    records=json.loads((suite/'run_status.json').read_text()) if args.resume and (suite/'run_status.json').exists() else []
    def checked_compare(dirs,out):
        if out.exists():
            import tempfile
            with tempfile.TemporaryDirectory(dir=suite) as temporary:
                return compare(dirs,Path(temporary)/'validation')
        return compare(dirs,out)
    def run(group,mode,count,fixture,condition='normal'):
        directory=BASE/group/f'{args.label}_{mode}'
        if mode=='baseline' and args.reuse_baselines and group!='regression':
            prior=BASE/group/f'{args.reuse_baselines}_baseline'
            if not (prior/'COMPLETED.json').exists():raise SystemExit(f'Missing baseline {prior}')
            return prior
        if args.resume and (directory/'COMPLETED.json').exists():
            print('REUSE completed Habitat records',group,mode,flush=True)
            previous=next((r for r in reversed(records) if r['group']==group and r['mode']==mode),None)
            if previous and previous.get('exit_code') not in (0,None):
                records.append(dict(group=group,mode=mode,directory=str(directory),exit_code=None,
                    reused_completed_simulator_records=True,previous_wrapper_exit_code=previous['exit_code']))
                (suite/'run_status.json').write_text(json.dumps(records,indent=2))
            return directory
        env={**os.environ,'BAMOS_OUTPUT':str(directory),'OBJECT_ERROR_CONDITION':condition,
             'BAMOS_MISS_RATE':'.2' if condition in ('false_negative','mixed_error') else '0.0','BAMOS_SEED':'100'}
        command=[str(ROOT/f'scripts/run_object_bayes_{mode}.sh'),f'habitat.dataset.data_path={fixture}',
                 f'habitat_baselines.test_episode_count={count}']
        print('START',group,mode,flush=True)
        with (suite/f'{group}_{mode}.log').open('w') as f:
            result=subprocess.run(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        records.append(dict(group=group,mode=mode,exit_code=result.returncode,directory=str(directory)))
        (suite/'run_status.json').write_text(json.dumps(records,indent=2))
        if result.returncode:raise SystemExit(f'FAILED {directory}; no results fabricated')
        print('END',group,mode,flush=True)
        return directory
    # Always gate new code on a fresh regression, including the disabled path.
    fixture5=ROOT/'results/fixtures/hm3d_five.json.gz'
    dirs={m:run('regression',m,5,fixture5) for m in ('baseline','shadow')}
    pairs=checked_compare(dirs,suite/'regression_shadow_gate')
    if not all(r['shadow_actions_identical'] for r in pairs):raise SystemExit('shadow gate FAILED')
    history=[json.loads(l) for l in (ROOT/'results/fixtures/historical_five.jsonl').open()]
    now=[json.loads(l) for l in (dirs['baseline']/'episodes.jsonl').open()]
    history_identical=all(a['actions']==b['actions'] for a,b in zip(history,now)) and len(history)==len(now)
    (suite/'regression_shadow_gate/gate.json').write_text(json.dumps(dict(shadow_actions_identical=True,
        baseline_history_actions_identical=history_identical),indent=2))
    if not history_identical:raise SystemExit('historical baseline regression FAILED')
    dirs['active']=run('regression','active',5,ROOT/'results/fixtures/hm3d_five.json.gz')
    checked_compare(dirs,suite/'regression')
    fixture=BASE/'source_analysis/expanded_fixture/hm3d_24.json.gz'
    if not fixture.exists():
        import shutil
        fixture.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/'results/fixtures/hm3d_24.json.gz',fixture)
    import hashlib
    expected=json.loads((ROOT/'results/fixtures/hm3d_24_manifest.json').read_text())['sha256']
    if hashlib.sha256(fixture.read_bytes()).hexdigest()!=expected:raise ValueError('Frozen fixture changed')
    for condition in args.conditions:
        dirs={}
        for mode in ('baseline','shadow','active'):
            dirs[mode]=run(condition,mode,24,fixture,condition)
            if mode=='baseline':failure_analysis(dirs[mode],suite/f'{condition}_baseline_failure_analysis.json')
            if mode=='shadow':
                pairs=checked_compare(dirs,suite/f'{condition}_shadow_pair')
                if not all(r['shadow_actions_identical'] for r in pairs):
                    raise SystemExit(f'{condition} shadow mismatch; active refused')
        pairs=checked_compare(dirs,suite/condition)
        if not all(r['shadow_actions_identical'] for r in pairs):
            raise SystemExit(f'{condition} shadow mismatch; inspect results before continuing')
    (suite/'COMPLETED.json').write_text(json.dumps({'status':'completed'}))

if __name__=='__main__':main()
