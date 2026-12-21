"""Compact, paired search metrics. Only independently verified hits count."""
from pathlib import Path
from collections import defaultdict, Counter
import csv
import json
import numpy as np
from run_search import OUT,ART,records,frames


def csvfile(path,rows):
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns)
        writer.writeheader()
        for row in rows:writer.writerow({k:'UNKNOWN' if v is None else v for k,v in row.items()})


def mean(seq):
    values=[v for v in seq if v is not None]
    return float(np.mean(values)) if values else None


def rate(a,b):return a/b if b else None


def differences(a,b):
    n=min(len(a),len(b))
    diff=[j for j in range(n) if a[j]!=b[j]]
    return (diff[0] if diff else n if len(a)!=len(b) else None),len(diff),n


def measure(d,reference):
    rows=defaultdict(list)
    truth=defaultdict(list)
    if d.name=='S':
        source=d.parent/'A'
        assert [(r['episode'],r['step'],r['pose'],r['action'],r['status']) for r in frames(d)]==[
            (r['episode'],r['step'],r['pose'],r['action'],r['status']) for r in frames(source)]
    else:source=d
    with (source/'verified.jsonl').open() as f:
        for row in frames(d):
            rows[row['episode']].append(row)
            truth[row['episode']].append(json.loads(next(f)))
        if f.readline():raise ValueError('misaligned evaluation')
    episodes=records(d)
    output=[];timing=[];quality=Counter();counts=Counter()
    for e,a in zip(episodes,reference):
        assert all(e[k]==a[k] for k in ('scene_id','episode_id','seed','target_category'))
        key=e['scene_id']+'::'+str(e['episode_id'])
        events=rows[key];labels=truth[key]
        assert [r['action'] for r in events]==e['actions']
        assert [r['step'] for r in events]==list(range(e['episode_steps']))
        timing.extend(r['ms'] for r in events)
        first=next((i for i,t in enumerate(labels) if t['hit']),None)
        earliest=first if not any(t['unknown'] for t in labels[:first]) else None
        prior=events[:first]
        before=events[first] if first is not None else None
        ranks=[(r['step'],r['rank']) for r in events if 'rank' in r]
        changed=[i for i,r in ranks if r['original']!=r['actual']]
        proposed=[i for i,r in ranks if r['original']!=r['proposal']]
        first_action,n_diff,n_pair=differences(e['actions'],a['actions'])
        visible=[t for t in labels if t['visible']]
        qmax=max((t['q'] for t in visible),default=None)
        wrong_nav=sum(t['goal']=='FALSE' and r['mode']=='navigate' for r,t in zip(events,labels))
        unknown_nav=sum(t['goal']=='UNKNOWN' and r['mode']=='navigate' for r,t in zip(events,labels))
        unknown=any(t['unknown'] or not t['aligned'] for t in labels)
        failure='success'
        if not e['success']:
            if labels[-1]['goal']=='FALSE' and events[-1]['mode']=='navigate':failure='false_goal_at_end'
            elif first is not None:failure='verified_detection_then_failed'
            elif unknown:failure='UNKNOWN'
            elif not visible:failure='no_target_support_25px'
            elif qmax>=.5:failure='higher_Q_no_verified_hit'
            else:failure='low_Q_no_verified_hit'
        for t in labels[:None if first is None else first+1]:
            if not t['visible'] or t['unknown']:continue
            for term in ('q','prior'):
                band=min(3,int(4*t[term]))
                quality[term,band,'zero_frames']+=int(t[term]==0)
                quality[term,band,'zero_hits']+=int(t[term]==0 and t['hit'])
                quality[term,band,'frames']+=1
                quality[term,band,'hits']+=int(t['hit'])
        for _,r in ranks:
            if d.name in 'EFS':
                # Diagnostic only: remove each term on this same history, prior to hysteresis.
                sem=np.array(r['semantic'])
                def top(term):
                    x=np.array([p[term] if p else 0. for p in r['terms']])
                    return int(np.argmax(sem+.01*x/(1+x)))
                counts['top_needs_gain']+=int(r['top_changed'] and top('boundary')!=r['order'][0])
                counts['top_needs_boundary']+=int(r['top_changed'] and top('gain')!=r['order'][0])
                counts['choice_needs_gain']+=int(r['actual']!=r['original'] and not r['held'][1] and
                     not r['cycles'][1] and top('boundary')!=r['actual'])
                counts['choice_needs_boundary']+=int(r['actual']!=r['original'] and not r['held'][1] and
                     not r['cycles'][1] and top('gain')!=r['actual'])
            counts['candidates']+=r['n']
            counts['multi']+=int(r['n']>1)
            counts['top_change']+=int(r['top_changed'])
            counts['held_original']+=int(r['held'][0])
            counts['held_new']+=int(r['held'][1])
            counts['cycles_original']+=r['cycles'][0]
            counts['cycles_new']+=r['cycles'][1]
            counts['top_change_lost_hold']+=int(r['top_changed'] and r['original']==r['proposal'] and r['held'][1])
            counts['top_change_lost_cycle']+=int(r['top_changed'] and r['original']==r['proposal'] and r['cycles'][1]>0)
            for part in r['terms']:
                if part is None:continue
                if 'gain' in part:
                    counts['valid_prediction']+=1
                    counts['gain_positive']+=int(part['gain']>0)
                    counts['boundary_positive']+=int(part['boundary']>0)
                    counts['gain_m2']+=part['gain']
                elif part['suppression']>0:counts['suppressed']+=1
        output.append(dict(stage=d.parent.name,group=d.name,episode=e['episode_id'],scene=Path(e['scene_id']).name,
            target=e['target_category'],success=int(e['success']),spl=e['spl'],steps=e['episode_steps'],
            path_m=e['path_length'],stop=int(e['actions'][-1]==0),false_stop=int(e['actions'][-1]==0 and not e['success']),
            outcome=int(e['success'])-int(a['success']),first_action_diff=first_action,
            changed_actions=n_diff,paired_actions=n_pair,verified_step=first,first_certain_step=earliest,
            target_range_m=labels[first]['distance'] if before else None,
            travel_before_m=before['distance'] if before else None,travel_until_hit_or_end_m=events[-1]['distance'] if not before else before['distance'],
            evidence_before_m2=sum(r['delta'] for r in prior),common_acc_before_m2=sum(r['acc_delta'] for r in prior),
            eligible=sum(r['visible'] for r in events),repeated=sum(r['repeated'] for r in events),novel=sum(r['new'] for r in events),
            improved_frames=sum(r['acc_delta']>1e-6 for r in events),
            known_unseen_m2=next(r['known_unseen'] for r in reversed(events) if 'known_unseen' in r),
            decisions=len(ranks),selected_changes=len(changed),proposal_changes=len(proposed),
            changed_before_action=sum(first_action is None or i<=first_action for i in changed),
            first_frontier_diff=changed[0] if changed else None,first_proposal=proposed[0] if proposed else None,
            invalid_pose_frames=sum(not t['aligned'] for t in labels),uncertain_detections=sum(t['unknown'] for t in labels),
            max_target_q=qmax,verified_wrong_nav_frames=wrong_nav,unknown_nav_frames=unknown_nav,
            failure=failure))
    def total(k):return sum(r[k] for r in output)
    def avg(k):return mean(r[k] for r in output)
    summary=dict(stage=d.parent.name,group=d.name,n=len(episodes),successes=total('success'),sr=avg('success'),
        spl=avg('spl'),steps=avg('steps'),path_m=avg('path_m'),false_stops=total('false_stop'),stops=total('stop'),
        false_stop_rate=rate(total('false_stop'),total('stop')),verified=sum(r['verified_step'] is not None for r in output),
        undiscovered_rate=mean(r['verified_step'] is None for r in output),first_verified_mean=avg('verified_step'),
        first_range_m=avg('target_range_m'),travel_before_m=avg('travel_before_m'),travel_censored_m=avg('travel_until_hit_or_end_m'),
        evidence_before_or_end_m2=avg('evidence_before_m2'),common_acc_before_or_end_m2=avg('common_acc_before_m2'),
        repeated_fraction=rate(total('repeated'),total('eligible')),new_fraction=rate(total('novel'),total('eligible')),
        improving_frame_fraction=rate(total('improved_frames'),total('steps')),known_unseen_m2=avg('known_unseen_m2'),
        decisions=total('decisions'),actual_changes=total('selected_changes'),proposed_changes=total('proposal_changes'),
        selection_rate=rate(total('selected_changes'),total('decisions')),top_change_rate=rate(counts['top_change'],total('decisions')),
        diverged_without_local_change=sum(r['first_action_diff'] is not None and not r['changed_before_action'] for r in output),
        changed_sequences=sum(r['first_action_diff'] is not None for r in output),
        paired_action_diff_rate=rate(total('changed_actions'),total('paired_actions')),
        p50_ms=float(np.percentile(timing,50)) if d.name!='A' else 0.,
        p95_ms=float(np.percentile(timing,95)) if d.name!='A' else 0.,
        observer_p50_ms=float(np.percentile(timing,50)),observer_p95_ms=float(np.percentile(timing,95)),
        valid_predict_rate=rate(counts['valid_prediction'],counts['candidates']) if d.name in 'EFS' else None,
        positive_gain_rate=rate(counts['gain_positive'],counts['valid_prediction']),
        wins=' '.join(r['episode'] for r in output if r['outcome']==1),
        losses=' '.join(r['episode'] for r in output if r['outcome']==-1),
        bad_pose=total('invalid_pose_frames'),**counts)
    for t in [25,50,100,200,500]:
        summary['discovery_by_'+str(t)]=mean(r['verified_step'] is not None and r['verified_step']<t for r in output)
    return output,summary,quality


def main():
    allrows=[];table=[];bands=[]
    for stage in ('normal','miss0.2','miss0.4','holdout'):
        root=OUT/stage
        if not root.is_dir():continue
        baseline=records(root/'A')
        for d in sorted(root.iterdir()):
            if not d.is_dir():continue
            rows,summary,q=measure(d,baseline)
            allrows.extend(rows);table.append(summary)
            for term in ('q','prior'):
                for b in range(4):
                    n=q[term,b,'frames'];k=q[term,b,'hits']
                    bands.append(dict(stage=stage,group=d.name,term=term,lower=b/4,frames=n,hits=k,rate=rate(k,n),
                                zero_frames=q[term,b,'zero_frames'],zero_hits=q[term,b,'zero_hits']))
            print(stage,d.name,summary['successes'],round(summary['spl'],4),summary['verified'],summary['actual_changes'],summary['changed_sequences'],summary['bad_pose'])
    csvfile(ART/'metrics.csv',table)
    csvfile(ART/'episodes.csv',allrows)
    csvfile(ART/'quality.csv',bands)


if __name__=='__main__':main()
