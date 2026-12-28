"""Fixed six-scene comparison. Each reference comes from the same original fixture ID."""
from pathlib import Path
import json,hashlib,gzip,sys
from scripts.audit.effective_memory_results import (CACHE,BASE,GROUP,RESIDUAL,trace,lines,save,
    matches,metrics,mean,paired,episode,events)
from vlfm.nbv.entrance_inspection import MODES
INDICES=[0,4,10,12,16,20]
NAMES=dict(zip(MODES,['Region Shadow','Geometry Peek','Semantic Peek','Shuffled Semantic Peek','Semantic without Peek']))
OUTPUT=GROUP/'inspection_pilot'
FIXTURE=CACHE/'six_scenes.json.gz'


def prepare(name):
    assert name in MODES
    if not FIXTURE.exists():
        src=json.load(gzip.open('results/fixtures/hm3d_24.json.gz'))
        src['episodes']=[episode(i)[0] for i in INDICES]
        with gzip.open(FIXTURE,'xt') as f:json.dump(src,f)
    assert json.load(gzip.open(FIXTURE))['episodes']==[episode(i)[0] for i in INDICES]
    assert all(len(episode(i)[1])>=2 for i in INDICES)
    meta=dict(method=NAMES[name],source=INDICES,seed=100,budget=500,backend='PointNav',
        uniform='expected_area_uniform',fixture=str(FIXTURE),selection='First multi-instance episode per scene in original order',
        pilot='First eligible approach within 0.5–2.5 m, camera sector, 1m dedup, cap six. Safe residual BFS 1–3 actions, no ordinary trigger. Two competing branches. One-time deferral if portal sector score strictly below median of three overlapping windows.',
        hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
        [str(FIXTURE),'scripts/eval/run_nbv_eval.py','vlfm/nbv/search_verify_nbv.py','vlfm/nbv/entrance_geometry.py','vlfm/nbv/entrance_inspection.py']})
    save(GROUP/name/'manifest.json',meta)


def pilot():
    records=[]
    summary={}
    ref=lines(BASE/'episodes_summary.jsonl')
    for name in ('uniform',)+MODES:
        d=BASE if name=='uniform' else GROUP/name
        if not (d/'episodes.csv').exists():continue
        rows=[ref[i] for i in INDICES] if d==BASE else lines(d/'episodes_summary.jsonl')
        label=NAMES.get(name,RESIDUAL)
        assert len(rows)==len(INDICES)
        results=[]
        for i,r in zip(INDICES,rows):
            ev=matches(r,i)
            seq=trace(d,r['ep_idx'])
            original=trace(BASE,i)
            assert len(seq)==500
            diag=[(j,k['inspection']) for j,k in enumerate(seq) if k.get('inspection')]
            proposed=[j for j,x in diag if x.get('proposed')]
            executed=[j for j,x in diag if x.get('execute')]
            delta=next((j for j,(a,b) in enumerate(zip(seq,original)) if a['action']!=b['action']),None)
            different=next((j for j,(a,b) in enumerate(zip(seq,original))
                if any(a.get(k)!=b.get(k) for k in ('rgb_fp','pose_xy','heading','action','nbv_decision'))),None)
            res=dict(method=label,episode=i,**metrics([x['discovery_step'] for x in ev['matches']],ev['n_gt']),
                tp=ev['n_tp'],fp=ev['n_fp'],trigger_count=len(proposed),semantic_checks=sum('defer' in x for j,x in diag),
                deferrals=sum(bool(x.get('defer')) for j,x in diag),peek_steps=sum(b-a for a,b in events(seq) if a in executed),
                first_action_difference=delta,first_record_difference=different,
                identical=delta is None,identical_records=different is None)
            records.append(res)
            results.append(res)
        report={k:mean([r[k] for r in results]) for k in ('auc','first','additional','recall_100','recall_250','recall_500')}
        report.update({k:sum(r[k] for r in results) for k in ('tp','fp','trigger_count','semantic_checks','deferrals','peek_steps','identical','identical_records')})
        lookup={r['method'] for r in records if r['method']!=label}
        report['paired_auc']={key:paired([r['auc']-ref['auc'] for r,ref in zip(results,[x for x in records if x['method']==key])],INDICES) for key in sorted(lookup)}
        summary[label]=report
        print(label,report['auc'],report['tp'],report['peek_steps'],report['deferrals'],report['identical_records'])
    save(OUTPUT/'episodes.csv',records)
    save(OUTPUT/'summary.json',summary)
    save(OUTPUT/'manifest.json',dict(selection=INDICES,seed=100,baseline=str(BASE),
        status='Exploratory paired six scenes; registration, geometry and 500 action budget unchanged.'))
    journal=Path('docs/UPDATE.md')
    text=journal.read_text()
    for variant,label in NAMES.items():
        if label not in summary:continue
        m=summary[label]
        heading=next(line for line in text.splitlines() if line.startswith('### ') and f'/{variant}`' in line)
        prefix,tail=text.split(heading,1)
        body,sep,rest=tail.partition('\n##')
        if '**结果**' not in body:
            note=(f"**结果**　六场景配对 MT-AUC {m['auc']:.4f}，TP {m['tp']}，FP {m['fp']}，"
                  f"触发 {m['trigger_count']}，额外观察 {m['peek_steps']} 步，暂缓 {m['deferrals']} 次，"
                  f"与原轨迹动作完全一致 {m['identical']}/6。")
            text=prefix+heading+body.rstrip()+'\n\n'+note+'\n'+sep+rest
    if text!=journal.read_text():journal.write_text(text)
    if 'Region Shadow' in summary and summary['Region Shadow']['identical']!=6:
        print('WARNING nonidentical Shadow actions. Use shadow as paired control and report difference.')


if __name__=='__main__':
    if len(sys.argv)>1:prepare(sys.argv[1])
    else:pilot()
