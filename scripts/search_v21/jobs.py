import os,subprocess,sys,json,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'runtime/search_v2'
OUT=ROOT/'runtime/search_v21'
ART=ROOT/'results/search_v21'
def trial(stage,g,i=None,branch=None):
    src=OLD/stage/('C' if i is None else ('M4' if g=='M5' else 'M1' if g=='MH' else 'M0')+'_s'+str(i))
    d=OUT/stage/(g if i is None else g+'_s'+str(i))
    if g=="MH" and stage=="multi_holdout":src=OLD/stage/("M0_s"+str(i))
    spec=json.loads((src/'trial_spec.json').read_text())
    if g=="MH" and stage=="multi_holdout":
        spec.update(group="M1",config=json.loads((OLD/"multi_main/M1_s0/trial_spec.json").read_text())["config"])
    if (d/'COMPLETED.json').exists():
        assert len((d/'episodes.jsonl').read_text().splitlines())==spec['count']
        return
    assert hashlib.sha256((ROOT/spec['fixture']).read_bytes()).hexdigest()==spec['fixture_sha256']
    d.mkdir(parents=True)
    spec.update(intervention=g,branch=branch)
    (d/'trial_spec.json').write_text(json.dumps(spec))
    if i is not None:(d/'shard_spec.json').write_bytes((src/'shard_spec.json').read_bytes())
    cfg=d/'search_v2_config.json'
    cfg.write_text(json.dumps(spec['config']))
    env=dict(os.environ,BAMOS_OUTPUT=str(d),SEARCH_V2_CONFIG=str(cfg),V21_GROUP=g,SEARCH_V2_GROUP=g,
        SEARCH_V2_REUSE_PORTS='1',OBJECT_BAYES_CONFIG=str(ROOT/'config/object_bayes/baseline.json'),
        OBJECT_BAYES_MODE='baseline',BAMOS_MODE='baseline',BAMOS_SEED='100',BAMOS_MISS_RATE='0',
        OBJECT_ERROR_CONDITION='normal',BRANCH_SPEC=json.dumps(branch))
    args=['bash','scripts/run_v21.sh','habitat.dataset.data_path='+str(ROOT/spec['fixture']),
          'habitat_baselines.test_episode_count='+str(spec['count'])]
    if i is not None:args.append('habitat.environment.max_episode_steps='+str(branch['step']+101 if branch else 500))
    print('START',d,flush=True)
    with (d/'job.log').open('w') as f:subprocess.run(args,env=env,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    assert (d/'COMPLETED.json').exists()
    print('DONE',d,flush=True)
if __name__=='__main__':
    groups=sys.argv[1:] or ['H','Replay','Nearest','Geometry','Random17','Random43','M5','SemFixed','NearFixed','MH']
    jobs=[]
    for g in groups:
        if g in ['H','Hfree']:jobs.append(('normal',g))
        else:
            for stage,n in [('multi_main',12),('multi_holdout',2)]:
                jobs.extend((stage,g,i) for i in range(n))
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda j:trial(*j),jobs))
