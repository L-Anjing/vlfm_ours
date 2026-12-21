"""Distinguish the explicit empty-frontier fallback from a native PointNav STOP."""
from stats import *
def main():
    z=[]
    for g,i,d,e in [*multi(),*multi(OUT)]:
        if g.startswith('Branch') or g=='Replay':continue
        t=e['episode_steps']-1;r=rows(d,'search_v2',e)[-1];a=r.get('decision')
        assert r['action']==e['actions'][-1] and r['mode']=='explore'
        stop=r['action']==0
        edge=not stop and t<499
        if edge:
            err=OUT/"map_edge.log"
            source=d/"console.log"
            if source.exists():
                log=source.read_text().splitlines()
                p=log.index("Reached edge of map, stopping.")
                with err.open("a") as stream:print(g,i,*log[p-2:p+1],file=stream)
            assert f"{g} {i} " in err.read_text()
        name='map_edge' if edge else 'budget' if not stop else 'pointnav' if a else 'empty'
        n=len(a['selection']['candidate_xy']) if a else 0
        dist=np.linalg.norm(np.array(a['chosen']['xy'])-r['pose'][:2]) if a else None
        z.append(dict(method=g,split=M[i]['split'],scene=M[i]['scene_name'],task=i,reason=name,steps=t+1,unused=499-t,
            candidates=n,goal_distance=dist,called_explicit_stop=e['stop_called'],holds=a['chosen']['hold_used'] if a else None))
    df=pd.DataFrame(z);assert len(df)==204
    save(df,'termination',True)
    print(df.groupby(['split','method','reason']).unused.agg(['size','sum']).unstack(fill_value=0))
    a=load('diagnosis')
    x=a.query('method=="M0"').merge(a.query('method=="M4"'),on=['split','task','id'],suffixes=('_0','_4')).merge(df[df.method=='M4'],on=['task','split'])
    x['cause4']=x.cause_4
    x['pair']=np.select([x.reported_0.notna()&x.reported_4.isna(),x.reported_0.isna()&x.reported_4.notna()],['loss','gain'],default='same')
    x['after_end']=x.reported_0>=x.steps
    y=x[x.pair!='same'][['split','task','id','pair','cause_0','cause4','reported_0','reported_4','reason','steps','after_end']]
    save(y,'changed_instances',True)
    print(y.groupby(['split','pair','reason']).after_end.agg(['size','sum']))
if __name__=='__main__':main()
