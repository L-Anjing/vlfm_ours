from analyze import *

def run():
    import verify_single,yaml
    fixture=json.load(gzip.open(ROOT/'results/fixtures/hm3d_24.json.gz'))
    d=OUT/'normal/H'
    dest=OUT/'single_h.json'
    if not dest.exists():
        r=verify_single.OfflineRenderer(yaml.safe_load((d/'hydra/.hydra/config.yaml').read_text()))
        try:
            verify_single.ROOT=OUT
            data=verify_single.verify_run(d,'normal','H',fixture,r,True)
            dest.write_text(json.dumps(data))
        finally:r.close()
    frames={};eps={};result=[]
    for g in 'ABCFGH':
        run=(OUT if g=='H' else OLD)/'normal'/g
        eps[g]=lines(run,'episodes')
        frames[g]=defaultdict(list)
        for f in lines(run,'search_v2'):frames[g][f['episode_id']].append(f)
        evals=read(dest if g=='H' else OLD/'single_verified/normal'/(g+'.json'))['per_episode']
        assert len(eps[g])==len(evals)==24
        for i,(e,a) in enumerate(zip(eps[g],evals)):
            fr=frames[g][key(e)]
            p=[f['decision']['chosen']['xy'] if f.get('decision') else None for f in fr]
            actions=e['actions'];ref=eps['A'][i]['actions']
            def diff(x,y):
                return next((i for i,(j,k) in enumerate(zip(x,y)) if j!=k),min(len(x),len(y)) if len(x)!=len(y) else None)
            def sha(x):return hashlib.sha256(json.dumps(x).encode()).hexdigest()
            result.append(dict(task=i,method=g,success=e['success'],spl=e['spl'],steps=len(actions),path=e['path_length'],
                resets=e['pointnav_reset_count_eval'],first=a['first_verified_detection_step'],diff_A=diff(actions,ref),
                diff_B=diff(actions,eps['B'][i]['actions']) if g!='A' else None,
                actions=sha(actions),frontiers=sha(p) if p else None,
                blocked=sum(bool(((f.get('decision') or {}).get('progress') or {}).get('would_release_without_gate')) for f in fr)))
    save(pd.DataFrame(result),'single',True)
    print(pd.DataFrame(result).groupby('method').agg(dict(success='sum',spl='mean',first=['count','mean'],resets='sum',blocked='sum')))
    for i in [9,13]:
        print('TASK',i)
        for g in 'BCFGH':
            e=eps[g][i];k=key(e)
            for t,(a,b) in enumerate(zip(frames['B'][k],frames[g][k])):
                if a['last_goal']!=b['last_goal'] or a['action']!=b['action']:
                    print(g,t,a['last_goal'],b['last_goal'],(b.get('decision') or {}).get('chosen'),(b.get('decision') or {}).get('progress'));break
        print('B vs A actions',eps['B'][i]['actions']==eps['A'][i]['actions'])
if __name__=='__main__':run()
