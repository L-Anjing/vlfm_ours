"""Retrospective matched contrasts with common support. No online imports."""
from stats import *
def stratified():
    # Match by pre-action fields only. Do not select examples based on outcomes.
    tab=load('decision_windows')
    a=tab.sort_values('t').drop_duplicates(['task','track','window'])
    out=[]
    for (sp,w),b in a.groupby(['split','window']):
        z=b.dropna(subset=['E','V']).copy()
        z['binV']=np.floor(z.V/.05)
        z['unknown_bin']=np.floor(z.boundary/350)
        z['quality_bin']=np.floor(z.support/100)
        z['d']=np.floor(z.dist/2)
        for cols in [['scene','binV'],['scene','binV','unknown_bin','quality_bin','d']]:
            pairs=[]
            for _,r in z.groupby(cols):
                for i,x in r.iterrows():
                    for j,y in r.iterrows():
                        if x.E<y.E:
                            pairs.append(dict(scene=x.scene,delta_E=y.E-x.E,delta_gain=x.new_report-y.new_report,
                                delta_visibility=x.new_visible-y.new_visible))
            if not pairs:continue
            v=pd.DataFrame(pairs)
            l,h=boot(v.scene,v.delta_gain)
            out.append(dict(split=sp,window=w,controls='+'.join(cols),n=len(v),scenes=v.scene.nunique(),
                gap=v.delta_E.mean(),lower_E_report_advantage=v.delta_gain.mean(),lower_E_visibility_advantage=v.delta_visibility.mean(),
                scene_balanced=v.groupby('scene').delta_gain.mean().mean(),low=l,high=h))
    save(pd.DataFrame(out),'matched_segments',True)
def check_persistence():
    groups={(g,i):e for g,i,d,e in [*multi(),*multi(OUT)]}
    tab=[]
    for g,h in [('M4','MH'),('M0','Replay'),('M0','Nearest'),('SemFixed','NearFixed')]:
        for k,i in groups:
            if k!=g:continue
            a=groups[g,i]['actions'];b=groups[h,i]['actions']
            div=next((j for j,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)) if a!=b else None)
            tab.append(dict(split=M[i]['split'],task=i,first=g,second=h,same=a==b,divergence=div))
    z=pd.DataFrame(tab)
    print(z.groupby(['first','second','split']).same.agg(['sum','size']))
    save(z,'sequences',True)
if __name__=='__main__':
    stratified()
    check_persistence()
