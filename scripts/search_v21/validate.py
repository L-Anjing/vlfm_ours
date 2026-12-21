"""Check experiment integrity before creating a new, non-overwriting diagnostic archive."""
from stats import *
import cv2
def check():
    with zipfile.ZipFile(ROOT/'archives/object_v2.zip') as z:
        m=json.loads(z.read('results/bayesian_object_map/source_analysis/original_current_manifest.json'))
    orig=ROOT.parent/'vlfm/vlfm'
    for k,v in m.items():
        p=orig/k
        assert ('link:'+os.readlink(p) if p.is_symlink() else sha(p))==v,k
    with zipfile.ZipFile(ROOT/'archives/phase0.zip') as z:
        old=z.read('results/phase0_baseline/source_git_status.txt')
    assert subprocess.check_output(['git','--no-optional-locks','-C',str(orig),'status','--porcelain=v1'])==old
    assert sha(ROOT/'archives/search_v2.zip')==read(V/'archive_manifest.json')['sha256']
    print('Original source manifest',len(m),'paths, git status, V2 archive: MATCH')
    b=load('single')
    assert b[b.method.isin(['F','G','H'])].groupby('task')[['actions','frontiers','resets','success','spl']].nunique().eq(1).all().all()
    assert len(b[b.method=='H'])==24
    print('H vs F vs G: same actions, goals, resets, success and SPL')
    a=load('ablation_tasks')
    assert len(a)==60+8*18 and not a.duplicated(['method','task']).any()
    assert len(load('diagnosis'))==952
    events=load('match_audit')
    assert events.true.sum()==events.confirmed_again.sum()==255
    print('Report check',events[['official','true','confirmed_again']].sum().to_dict())
    for g,i,d,e in multi():
        assert all(v['aligned'] for v in gt(g,i)['frames'])
    new=list(multi(OUT))
    counts=Counter(g for g,i,d,e in new)
    for g in ['Replay','Nearest','Geometry','Random17','Random43','M5','SemFixed','NearFixed','MH']:
        assert counts[g]==18,g
    assert sum(v for k,v in counts.items() if k.startswith('Branch'))==14
    print('Additional runs',len(new)+24,counts)
    errors=[]
    for g,i,d,e in new:
        if g.startswith('Branch'):continue
        assert e['seed']==100 and e['episode_steps']<=500
        assert read(d/'trial_spec.json')['fixture_sha256']==sha(ROOT/read(d/'trial_spec.json')['fixture'])
        assert len(rows(d,'instance_reports',e))==len(report_events(gt(g,i),d,i,e))
        for f in gt(g,i)['frames']:
            if not f['aligned']:errors.append((g,i,f['t']))
    print('Unverified intervention report frames',errors)
    assert len(load('branches'))==42 and not load('branches').unknown.any()
    for p in ART.glob('*.mp4'):
        cap=cv2.VideoCapture(str(p));j=0
        n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        while cap.read()[0]:j+=1
        cap.release()
        assert n==j>0
        print(p.name,n)
    for p in ART.glob('*.png'):assert cv2.imread(str(p)) is not None
    for p in ART.glob('*.csv'):assert len(pd.read_csv(p))
    print('Tables, MP4 and images readable')
def archive():
    dest=ROOT/'archives/search_v21.zip'
    keep=[]
    for p in sorted(OUT.rglob('*')):
        if not p.is_file():continue
        rel=p.relative_to(OUT)
        if rel.parts[0]=='runtime' or p.name.startswith('native_') or p.suffix=='.png':continue
        if p.name in ['console.log','job.log'] or 'tb' in rel.parts or 'legacy' in rel.parts:continue
        if p.suffix=='.log' and not (p.name.startswith('tests_') or p.name in ('map_edge.log','matrix.log','jobs.log','test_diag.log','single.log')):continue
        if p.suffix not in ['.npz','.json','.jsonl','.csv','.yaml','.log','.txt','.gz']:continue
        keep.append(p)
    keep+=sorted((ROOT/'scripts/search_v21').glob('*.py'))+[ROOT/'scripts/run_v21.sh']
    keep+=sorted(ART.glob('*.csv'))
    keep.append(ART/"README.md")
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in keep:z.write(p,str(p.relative_to(ROOT)))
    with zipfile.ZipFile(dest) as z:
        assert len(z.namelist())==len(keep) and z.testzip() is None
        for p in keep:assert p.read_bytes()==z.read(str(p.relative_to(ROOT)))
    print('Archive verified',dest,len(keep),dest.stat().st_size,sha(dest))
if __name__=='__main__':
    check()
    if '--archive' in sys.argv:archive()
