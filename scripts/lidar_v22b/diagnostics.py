"""Validation checks and candidate-level postprocessing. No live imports."""
from study import *
from vlfm.lidar_b.lookahead import rank
def check(ids,part=False):
    prefixes=[];allrows=[];vids=[];cases=[]
    data=pd.read_csv((base if part else dest)/'episodes.csv')
    refs=tasks()
    for i in ids:
        saved={}
        bnds=None
        for g in groups:
            p=path(i,g)
            a=read(p/'done.json');gt=read(p/'gt.json')
            v=read(p/'video.json');d=lines(p,'decisions');r=lines(p,'search_v2');saved[g]=d
            if bnds is None:bnds=v['bounds']
            assert bnds==v['bounds'] and sha(dest/v['video'])==v['sha256']
            rec=data[(data.method==g)&(data.task==i)].iloc[0]
            assert v['action_sha256']==rec['action_sha256'] and v['unique']==rec['unique'] and v['steps']==rec['steps']
            assert len(gt['unknown'])==0 and a['episode_id']==refs[i][1]['episode_id'] and str(i)==str(F['episodes'][i]['episode_id'])
            assert a['scene_id'].endswith(F['episodes'][i]['scene_id']) and not gt['collision_diff']
            v.update(redundant_m=rec.redundant_search_distance_m,start=M[i]['start_position'],rotation=M[i]['start_rotation'],split=M[i]['split'])
            vids.append(v)
            for t,x in enumerate(d):
                if not x.get('choices'):continue
                scores=x['scores'];fs=x['features'];allowed=x['allowed'];alt=x['choices']
                dist=[np.linalg.norm(np.asarray(f['xy'])-r[t]['pose'][:2]) for f in fs]
                # Remove lidar from G by applying the same binary gate to camera supports.
                fb=[dict(f,cam=dict(f['cam'],acc=f['cam'].get('binary'))) for f in fs]
                pure_bin=rank('F',[f['V'] for f in fs],fb,dist,allowed)['choice']
                for j,f in enumerate(fs):
                    m=f['cam'] if g=='F' else f
                    allrows.append(dict(task=i,t=t,method=g,frontier_id=j,x=f['xy'][0],y=f['xy'][1],allowed=j in allowed,
                        original=x['original']==j,selected=x['chosen']==j,V=f['V'],local=f['local'],ray=f['gain'],support=f['support'],
                        repeat_binary=m.get('binary'),repeat_acc=m.get('acc'),repeat_max=m.get('maximum'),
                        penalty=scores['penalty'][j],bonus=scores['bonus'][j],score=scores['score'][j],camera_only_binary=pure_bin))
                if x['chosen']!=x['original'] or max(scores['penalty'])>0 or alt['G']!=alt['H']:
                    cases.append(dict(task=i,t=t,g=g,reason=x['reason'],chosen=x['chosen'],**alt,original=x['original'],
                        max_penalty=max(scores['penalty']),baseline_gain=fs[x['original']]['gain'],selected_gain=fs[x['chosen']]['gain']))
        for g,h in pairs:
            u,v=saved[g],saved[h]
            t=first_diff([x['action'] for x in u],[x['action'] for x in v])
            n=min(len(u),len(v),t+1 if t is not None else 500)
            for j in range(n):
                for key in ['raw_hash','map_hash','vc_hash']:
                    assert u[j][key]==v[j][key],(g,h,i,j,key)
            k=first_diff([x.get('goal') for x in u],[x.get('goal') for x in v])
            prefixes.append(dict(task=i,pair=g+h,first_action=t,first_goal=k,same_inputs=n,split=M[i]['split']))
    pd.DataFrame(prefixes).to_csv(base/'prefix.csv',index=False)
    pd.DataFrame(cases).to_csv(base/'interventions.csv',index=False)
    tab=pd.DataFrame(allrows)
    tab.to_csv(base/'candidates.csv',index=False)
    root=base if part else dest
    fd=pd.read_csv(root/'frontier_decisions.csv')
    ids=tab.query('method=="G" and frontier_id==0').set_index(['task','t']).camera_only_binary
    fd.loc[fd.method=='G','shadow_without_lidar']=[ids.loc[v.task,v.t] for v in fd.query('method=="G"').itertuples()]
    fd.to_csv(root/'frontier_decisions.csv',index=False)
    pd.DataFrame(vids).to_csv(root/'video_index.csv',index=False)
    print('Validated',len(prefixes),'paired prefixes,',len(vids),'videos,',len(allrows),'candidates')
if __name__=='__main__':check(list(map(int,sys.argv[1:])) or sorted(tasks()),len(sys.argv)>1)
