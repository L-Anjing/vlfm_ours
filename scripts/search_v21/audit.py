from jobs import *
import zipfile,collections,gzip,csv
import numpy as np
def read(p):return json.loads(p.read_text())
def lines(d,k):
    p=d/(k+'.jsonl')
    return list(map(json.loads,p.open())) if p.exists() else []
V=ROOT/'results/search_v2'
F=json.load(gzip.open(V/'hm3d_multi.json.gz'))
M=read(V/'multi_manifest.json')['episodes']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def multi(root=OLD):
    for stage in ['multi_main','multi_holdout']:
        for d in sorted((root/stage).glob('*_s*')):
            if not (d/'COMPLETED.json').exists():continue
            group=d.name.split('_')[0]
            ids=read(d/'shard_spec.json')['task_indices']
            eps=lines(d,'episodes')
            assert len(eps)==len(ids)
            for i,e in zip(ids,eps):
                assert e['scene_id'].endswith(M[i]['scene'])
                yield group,i,d,e
def key(e):return e['scene_id']+'::'+str(e['episode_id'])
def rows(d,k,e):return [x for x in lines(d,k) if x['episode_id']==key(e)]
def audit():
    archive=ROOT/'archives/search_v2.zip'
    assert sha(archive)==read(V/'archive_manifest.json')['sha256']
    z=zipfile.ZipFile(archive)
    assert z.testzip() is None
    stages=collections.Counter()
    for stage in ['normal','miss0.2','miss0.4','multi_main','multi_holdout']:
        for d in (OLD/stage).iterdir():
            spec=read(d/'trial_spec.json')
            assert sha(ROOT/spec['fixture'])==spec['fixture_sha256']
            for name in ('trial_spec.json','common_observation.jsonl','episodes.jsonl','search_v2.jsonl','detection_reports_eval.jsonl','instance_reports.jsonl'):
                p=d/name
                if p.exists():assert z.read(str(p.relative_to(ROOT)))==p.read_bytes()
            eps=lines(d,'episodes')
            assert all(len(x['actions'])==x['episode_steps'] and x['seed']==100 for x in eps)
            stages[stage]+=len(eps)
    print(stages)
    assert sum(stages.values())==420
    for name in ['episodes','metrics','paired_multi','paired_single','multi_episodes','evidence_quality']:
        print(name,len(list(csv.DictReader((V/(name+'.csv')).open()))))
    print('manifest',read(V/'manifest.json').keys())
    for g in ('M0','M1','M2','M4'):
        for split in ['main','holdout']:
            allgt=set();allrep=set();k=[];n=[];steps=0
            for a,i,d,e in multi():
                if a!=g or M[i]['split']!=split:continue
                shard=json.load(gzip.open(ROOT/read(d/'trial_spec.json')['fixture']))
                t=shard['episodes'][int(e['episode_id'])]
                assert all(t[x]==F['episodes'][i][x] for x in ['start_position','start_rotation','scene_id'])
                old=next(x for x in read(OLD/'multi_verified'/d.parent.name/(d.name+'.json'))['per_episode'] if x['fixture_index']==i)
                r=set(M[i]['reachable_target_ids'])
                hit={x['gt_instance_id'] for x in old['verified_reports'] if x['outcome']=='true'}&r
                n.append(len(r));k.append(len(hit));steps+=e['episode_steps']
                allgt.update((M[i]['scene_name'],x) for x in r)
                allrep.update((M[i]['scene_name'],x) for x in hit)
            if n:print(g,split,len(n),steps,sum(k),sum(n),np.mean(np.array(k)/n),sum(k)/sum(n),len(allrep),len(allgt))
    for g in 'ABCEFG':
        ep=lines(OLD/'normal'/g,'episodes')
        print(g,sum(x['success'] for x in ep),np.mean([x['spl'] for x in ep]),sum(x['actions']!=y['actions'] for x,y in zip(ep,lines(OLD/'normal/F','episodes'))))
if __name__=='__main__':audit()
