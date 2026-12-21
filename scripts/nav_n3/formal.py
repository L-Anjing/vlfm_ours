from navdata import *
import subprocess,time
from concurrent.futures import ThreadPoolExecutor
from vlfm.navigation.discrete import Params
def freeze():
    files=[*Path('vlfm/navigation').glob('*.py'),Path('vlfm/navigation/discrete.cpp'),
       *[Path('scripts/nav_n3')/x for x in ['runner.py','navdata.py','lifetime.py','local.py','replay3.py']],
       Path('scripts/nav_backend/live.py'),Path('scripts/nav_backend/analyze_fourway.py'),
       Path('vlfm/policy/itm_policy.py'),Path('vlfm/policy/base_objectnav_policy.py')]
    histfiles=[old/x for x in ['README.md','README_N2L.md','manifest_n2.json','manifest_n2l.json','metrics_fourway.csv','episodes_fourway.csv']]
    histfiles.extend(p for g in hist for i in tasks for p in path(g,i).glob('*') if p.is_file())
    spec=dict(seed=100,budget=500,tasks=manifest['tasks'],fixture_hash=sha(fixture),config_hash=sha(cfgfile),history=hist,groups=fresh,
        revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        planner=Params.load(cfg).to_dict(),stop=pc.pointnav_stop_radius,approach_radius=.25,thresholds=[.25,.50,.75],
        lifetime='Adjacent anchor, local unknown overlap and normal. Measured area >= .25 m2 or >=20 new endpoint cells with boundary change.',
        code={str(p):sha(p) for p in files},historical={str(p.relative_to(root)):sha(p) for p in histfiles})
    p=dest/'manifest_n3.json'
    if not p.exists():p.write_text(json.dumps(spec,indent=2))
    assert read(p)==spec
def one(arg):
    g,i=arg
    if (path(g,i)/'complete').exists():return
    with (base/f'logs/{g}_{i}.log').open('a') as out:
        rc=subprocess.call(['bash','scripts/run_n3.sh','runner',g,str(i),'formal'],stdout=out,stderr=subprocess.STDOUT)
    print('EXIT',g,i,rc,flush=True)
if __name__=='__main__':
    freeze()
    assert len(list((base/'controlled').glob('s[0-9]*.json')))>=30
    work=[(g,i) for i in [7,8,4,12,18,14,1,0,11,17,20,21] for g in ['N3_full','N3_C','N3_A','N3_raw','N1c','N2c','N2Lc']]
    with ThreadPoolExecutor(int(sys.argv[1])) as pool:list(pool.map(one,work))
