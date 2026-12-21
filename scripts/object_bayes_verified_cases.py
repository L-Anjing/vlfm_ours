"""Offline plots and partial attribution for a completed frozen cohort."""
from collections import defaultdict
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1] / 'results/bayesian_object_map'
parser = argparse.ArgumentParser()
parser.add_argument('--label', default='object_v1')
label = parser.parse_args().label
truth = root / 'comparison/semantic_verification'
out = root / 'comparison' / label / 'final'
out.resolve().relative_to(root.resolve())
if (out/'semantic_summary.json').exists():raise SystemExit('Existing summary preserved')
cases, failures, metrics = {}, {}, {}
for group in ('normal', 'false_positive', 'false_negative', 'mixed_error'):
    for mode in ('baseline', 'shadow', 'active'):
        run = Path(json.loads((out.parent/group/'inputs.json').read_text())[mode])
        folder = truth if run.name.startswith('object_v1_') else truth / label
        source = folder / (group + '_' + mode) / 'metrics.json'
        data = json.loads(source.read_text()) if source.exists() else {}
        metrics[group + '/' + mode] = {k:v for k,v in data.items()
                                      if k not in ('first_true_detections','hypotheses')}
        if mode == 'baseline':
            labels = {(e['scene'],e['episode']):e for e in data.get('first_true_detections',[])}
            failures[group] = []
            for e in map(json.loads,(run/'episodes.jsonl').open()):
                if e['success']:continue
                det = labels.get((e['scene_id'],str(e['episode_id'])),{})
                signals = []
                if det.get('status') == 'NOT DETECTED' or e['first_target_detection_step'] is None:
                    signals.append('A: no true report in available observations')
                if e['actions'][-1] == 0:signals.append('E: unsuccessful STOP')
                elif e['action_mode_counts'].get('navigate',0):signals.append('D: navigation attempted, no successful stop')
                failures[group].append(dict(episode=e['episode_id'],scene=e['scene_id'],signals=signals,
                    verified_true_step=det.get('first_verified_true_detection'),root_cause='NOT AVAILABLE'))
        if mode != 'active' or not data:continue
        histories = defaultdict(list)
        for r in map(json.loads,(run/'object_observations.jsonl').open()):
            histories[r['episode_id'],r['hypothesis_id']].append(r)
        for h in data['hypotheses']:
            rows = histories[h['episode_id'],h['hypothesis_id']]
            if not rows:continue
            pos = [r for r in rows if r['updated'] and r['observation_type']=='POSITIVE']
            if h['label']=='TRUE' and len(pos)>=3:cases.setdefault('True / repeated positives',(group,rows))
            if h['label']=='FALSE' and h['rejected']:cases.setdefault('False / rejected',(group,rows))
            if h['label']=='TRUE' and any(r['updated'] and r['observation_type']=='NEGATIVE'
                 and r['status_before']==r['status']=='accepted' and any(p['frame_id']>r['frame_id'] for p in pos)
                 for r in rows):cases.setdefault('True / miss retained, redetected',(group,rows))
fig,axes=plt.subplots(1,3,figsize=(13,3.6),constrained_layout=True,sharey=True)
manifest={}
for ax,title in zip(axes,['True / repeated positives','False / rejected','True / miss retained, redetected']):
    ax.set_title(title)
    if title not in cases:
        ax.text(.1,.5,'NOT OBSERVED');manifest[title]='NOT OBSERVED';continue
    group,rows=cases[title]
    e=rows[0];ep=e['episode_id'].split('::')[-1]
    manifest[title]=dict(condition=group,episode=e['episode_id'],hypothesis=e['hypothesis_id'])
    ax.step([r['frame_id'] for r in rows],[r['belief_after'] for r in rows],where='post',color='#294564')
    for kind,c in [('POSITIVE','#008565'),('NEGATIVE','#cd533a')]:
        hits=[r for r in rows if r['updated'] and r['observation_type']==kind]
        ax.scatter([r['frame_id'] for r in hits],[r['belief_after'] for r in hits],s=18,color=c,label=kind)
    for y in (.2,.7):ax.axhline(y,ls=':',color='gray')
    ax.set(ylim=(-.04,1.04),xlabel=f"{group} / episode {ep} / H{e['hypothesis_id']} / frame")
axes[0].set_ylabel('Existence belief');axes[0].legend(fontsize=7)
fig.savefig(out/'verified_cases.png',dpi=150)
(out/'semantic_summary.json').write_text(json.dumps(dict(cases=manifest,metrics=metrics,baseline_failures=failures),indent=2))
print(manifest)
