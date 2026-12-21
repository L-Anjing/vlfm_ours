"""Verify the fixed V2.2-A runs and produce a self-checking compact archive."""
import re
from importlib.metadata import version
from summary import *

def check_original():
    with zipfile.ZipFile(ROOT/'archives/object_v2.zip') as z:
        hashes=json.loads(z.read('results/bayesian_object_map/source_analysis/original_current_manifest.json'))
    original=ROOT.parent/'vlfm/vlfm'
    for k,v in hashes.items():
        f=original/k
        assert ('link:'+os.readlink(f) if f.is_symlink() else sha(f))==v,k
    with zipfile.ZipFile(ROOT/'archives/phase0.zip') as z:
        status=z.read('results/phase0_baseline/source_git_status.txt')
    assert subprocess.check_output(['git','--no-optional-locks','-C',str(original),'status','--porcelain=v1'])==status
    assert sha(ROOT/'archives/search_v2.zip')==read(V/'archive_manifest.json')['sha256']
    assert sha(ARCH)=='b615e9a5a397e7869ad9f0ae451ce856526df9014c29c0caa2af1310adc0b96c'
    return dict(original_verified_paths=len(hashes),original_git_status_sha256=hashlib.sha256(status).hexdigest())

def video_checks():
    videos={}
    for name in ('mapping','prediction','actions','frontier'):
        cap=cv2.VideoCapture(str(DEST/(name+'.mp4')))
        n=0
        while True:
            ok,f=cap.read()
            if not ok:break
            assert f.shape==(864,1440,3)
            n+=1
        assert n==int(cap.get(cv2.CAP_PROP_FRAME_COUNT))>0
        videos[name]=dict(decoded=n,fps=cap.get(cv2.CAP_PROP_FPS),width=1440,height=864)
        cap.release()
    return videos

def manifest(files):
    tests={}
    for file in sorted(TMP.glob('test_*.log')):
        text=file.read_text()
        if 'Ran ' not in text:continue
        assert 'OK' in text.splitlines() and 'FAILED (' not in text
        tests[file.stem]=int(re.search(r'Ran (\d+) tests',text)[1])
    assert sum(tests.values())>=105
    records=[]
    for i,(d,e) in sorted(tasks().items()):
        path=TMP/str(i)
        done=read(path/'done.json')
        assert done['beams']==19200 and done['n']==len(e['actions'])==read(path/'captured.json')['frames']
        record={k:M[i][k] for k in ('scene_name','target_category','start_position','start_rotation','split')}
        record.update(task=i,archive_shard=d.name,actions=e['actions'],camera_off_comparison=read(path/'captured.json')['compare_off'],
                      action_sha256=hashlib.sha256(bytes(e['actions'])).hexdigest(),source_config_sha256=sha(d/'search_v2_config.json'))
        records.append(record)
    a=table('actions');q=table('queries');f=table('frontiers').dropna(subset=['branch'])
    assert len(records)==18 and sum(len(x['actions']) for x in records)==8034
    assert (a.groupby(['task','t','method']).candidate.nunique()==3).all() and len(a)==396*3*5
    assert len(q)==19200 and (q.groupby(['task','t','H','mode']).method.nunique()==5).all()
    assert len(f)==14*2*5 and (f.actual_steps==25).all()
    assert len(table('selected'))==355*5
    shadows=pd.read_csv(TMP/'shadow.csv')
    assert len(shadows)==7 and shadows[['actions','rgb','frontiers','goals']].all().all()
    for i in [6,15]:
        p=TMP/str(i)
        assert (p/'off/depth.tsv').read_bytes()==(p/'shadow/depth.tsv').read_bytes()
    deps=['habitat-sim','habitat-lab','numpy','scipy','pandas']
    details=dict(project='MID-360-like simulated LiDAR',seed=100,policy='M0 shadow only',
        versions={pkg:version(pkg) for pkg in deps},python=sys.version,executable=sys.executable,
        camera=CFG['agents']['main_agent']['sim_sensors']['depth_sensor'],fx=FX,fy=FX,vfov=VFOV,
        lidar=asdict(S.c),scans_per_recorded_state=1,nominal_points=S.c.count,
        directions_per_phase=[len(S.pattern(j)[0]) for j in range(32)],
        map=dict(bev_cell_m=.05,voxel_m=.1,slab_m=[.12,.88],inflation_cells=4,camera_stride=4,bev_rays=320),
        evaluation=dict(query_stride=25,extra_steps=[1,5,12,15],horizons=HORIZONS,labels=[10,25,50,100],
          frontier_approach_limit=25,branch_count=len(BR),actions_per_branch=25,
          action_states=len(a)//15,pose_windows=len(q)//10,bootstrap_scene_resamples=3000),
        trajectories=records,tests=tests,videos=video_checks(),isolation=check_original(),
        hashes={str(p.relative_to(ROOT)):sha(p) for p in files+[ROOT/'archives/search_v2.zip',ARCH,
            V/'multi_manifest.json',ROOT/'results/search_v21/diagnosis.csv',ROOT/'vlfm/search_v2/surface_evidence.py']})
    (DEST/'manifest.json').write_text(json.dumps(details,indent=2)+'\n')
    print(details['isolation'],tests,details['videos'],flush=True)

def main():
    sources=[]
    for query in ['vlfm/lidar/*.py','vlfm/lidar/grid.cpp','scripts/lidar_v22a/*.py','scripts/run_lidar*.sh','test/lidar/*.py']:
        sources+=sorted(ROOT.glob(query))
    outputs=sorted(p for p in DEST.iterdir() if p.is_file() and p.name!='manifest.json')
    manifest(sources+outputs)
    if '--pack' not in sys.argv:return
    assert (DEST/'README.md').is_file()
    paths=sources+[p for p in outputs if p.suffix in ('.csv','.md')]+[DEST/'manifest.json']
    for pattern in ('*.csv','*.log','lowres/*.csv','profile*.npz','[0-9]*/*.csv','[0-9]*/*.json',
                    '[0-9]*/lead.npz','[0-9]*/qa.npz','[0-9]*/timings.npz','[0-9]*/p.npy',
                    '[0-9]*/value*.npz','15/first_depth_mismatch/job.log'):
        paths.extend(sorted(p for p in TMP.glob(pattern) if p.stat().st_size))
    for kind in ('shadow','off'):
        for file in ('actual_imports.json','comparison.json','COMPLETED.json','depth.tsv','run_metadata.json','episodes.jsonl',
                     'common_observation.jsonl','search_v2.jsonl','hydra/.hydra/config.yaml'):
            paths.extend(sorted(TMP.glob(f'[0-9]*/{kind}/{file}')))
    dest=ROOT/'archives/lidar_v22a.zip'
    with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            assert p.is_file() and not p.is_symlink()
            z.write(p,str(p.relative_to(ROOT)))
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None and len(set(z.namelist()))==len(paths)
        for p in paths:assert p.read_bytes()==z.read(str(p.relative_to(ROOT)))
    print(len(paths),'verified files',dest.stat().st_size,'bytes',sha(dest))

if __name__=='__main__':main()
