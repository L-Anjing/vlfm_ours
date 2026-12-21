"""No label or held-out frame enters an online map."""
from evaluate import *
from scipy.stats import spearmanr
from itertools import combinations

def table(key):
    return pd.concat([pd.read_csv(TMP/str(i)/(key+'.csv')) for i in sorted(tasks()) if (TMP/str(i)/(key+'.csv')).exists()],ignore_index=True)
def csvout(x,name,folder=DEST):
    x.to_csv(folder/(name+'.csv'),index=False,na_rep='UNKNOWN',float_format='%.7g')
def rho(x,y):
    return spearmanr(x,y,nan_policy='omit')[0] if pd.Series(x).nunique()>1 and pd.Series(y).nunique()>1 else np.nan
def interval(x):
    if len(x)<2:return [np.nan]*2
    return np.quantile(np.random.default_rng(100).choice(np.asarray(x),(3000,len(x))).mean(1),[.025,.975])
def quality_summary():
    a=table('coverage').groupby('task').tail(1)
    z=table('lead')
    b=a.merge(z[z.kind=='all'],on=['task','scene','split'])
    rows=[];cats=[]
    for sp,j in b.groupby('split'):
        total=j.sum(numeric_only=True)
        vals=[];errors=[];NN=[];seam=[];possible=0
        for i in j.task:
            q=np.load(TMP/str(i)/'qa.npz')
            errors.append(q['depth']);NN.append(q['nn']);seam.append(q['seam']);possible+=int(q['possible'])
            t=np.load(TMP/str(i)/'lead.npz')
            dt=t['step']-t['prior'];vals.extend(dt[(dt>0)&(t['prior']>=0)])
        out=dict(split=sp,episodes=len(j),frames=sum(read(TMP/str(i)/'captured.json')['frames'] for i in j.task),
            extra_area=total.laser_only/total.camera,extra_surface=total.sl_only/total.sc,
            laser_unseen=total.sl_only/total.sl,early_fraction=total.early/total.n,
            mean_lead=total.total_steps/total.early,median_lead=np.median(vals),p25=np.percentile(vals,25),p75=np.percentile(vals,75),
            lead_distance=total.metres/total.early,overlap_depth=sum(map(len,errors))/possible)
        for k in ['laser','camera','laser_only','camera_only','both','sl','sc','sl_only','sc_only','overlap','contradiction','occupied_iou']:
            out[k]=j[k].mean()
        for k in ['same','camera_first','missing','lead5','lead10','lead25','lead50','lead100']:out[k]=total[k]/total.n
        for k,arr in [('depth',errors),('nn',NN),('seam',seam)]:
            u=np.concatenate(arr)
            out[k+'_n']=len(u)
            for q in [50,90,95]:out[k+str(q)]=np.percentile(u,q)
        rows.append(out)
    csvout(pd.DataFrame(rows),'metrics')
    for (sp,k),v in z.groupby(['split','kind']):
        s=v.sum(numeric_only=True)
        cats.append(dict(split=sp,kind=k,n=s.n,early=ratio(s.early,s.n),mean=ratio(s.total_steps,s.early),distance=ratio(s.metres,s.early)))
    csvout(pd.DataFrame(cats),'category',TMP)
    b['height_change']=[read(TMP/str(i)/'captured.json')['height_change'] for i in b.task]
    csvout(b,'episodes')
    ms=collections.defaultdict(list)
    for i in b.task:
        q=np.load(TMP/str(i)/'qa.npz')
        for k,v in zip(['render_all','sample_ranges'],q['time'].T):ms[k].extend(v)
        a=np.load(TMP/str(i)/'timings.npz')
        for k in a.files:ms[k].extend(a[k])
    csvout(pd.DataFrame([dict(component=k,n=len(v),p50=np.median(v),p95=np.percentile(v,95)) for k,v in ms.items()]),'latency')

def prediction():
    a=table('queries')
    rows=[];cond=[]
    for (sp,mode,h,m),d in a.groupby(['split','mode','H','method']):
        err=d.area-d.actual
        out=dict(split=sp,mode=mode,H=h,method=m,n=len(d),zero_support=(d.valid==0).sum(),
            positive_n=(d.actual>0).sum(),new_iou_positive=d.loc[d.actual>0,'new_iou'].mean(),
            false_new_when_empty=((d.actual==0)&(d.area>0)).sum(),
            actual=d.actual.mean(),predicted=d.area.mean(),support=d.support.mean(),unknown=d.unknown.mean(),
            lookahead=ratio(d.prior.sum(),d.seen_later.sum()),area_prior=ratio(d.known_new.sum(),d.new_count.sum()),
            vis_iou=d.vis_iou.mean(),new_iou=d.new_iou.mean(),iou_n=d.new_iou.count(),supported_iou=d.supported_iou.mean(),
            supported_new=d.supported_new_iou.mean(),mae=err.abs().mean(),rmse=np.sqrt(np.mean(err**2)),rho=rho(d.area,d.actual),
            valid_rho=rho(d.area.where(d.valid==1),d.actual),occlusion_fp=ratio(d.occlusion_fp.sum(),d.occlusion_n.sum()),
            short_hit=ratio(d.short_hit.sum(),d.occlusion_n.sum()))
        if m not in 'AB':
            out.update(actual_ev_n=d.actual_evidence.count(),precision=ratio(d.tp.sum(),d.n_pred.sum()),recall=ratio(d.tp.sum(),d.n_true.sum()),
                supported_recall=ratio(d.tp.sum(),d.n_supported.sum()),surface_iou=d.surface_iou.mean(),
                surface_mae=(d.surface-d.actual_surface).abs().mean(),surface_rho=rho(d.surface,d.actual_surface),
                evidence_rho=rho(d.evidence.fillna(0),d.actual_evidence),evidence_valid_rho=rho(d.evidence,d.actual_evidence),
                binary_for_evidence=rho(d.surface,d.actual_evidence))
        rows.append(out)
        for axis in ['context','motion','scene']:
            for k,x in d.groupby(axis):
                cond.append(dict(split=sp,mode=mode,H=h,method=m,by=axis,name=k,n=len(x),iou=x.vis_iou.mean(),
                    new_iou=x.new_iou.mean(),support=x.support.mean(),rho=rho(x.area,x.actual),mae=(x.actual-x.area).abs().mean()))
    csvout(pd.DataFrame(rows),'prediction');csvout(pd.DataFrame(cond),'conditions',TMP)
    paired=[]
    for (sp,mode,h),d in a.groupby(['split','mode','H']):
        for k in ['vis_iou','absolute_error']:
            d=d.copy();d['absolute_error']=(d.area-d.actual).abs()
            tab=d.groupby(['scene','method'])[k].mean().unstack()
            for m,n in [('B','A'),('D','B'),('D','C'),('E','C')]:
                diff=tab[m]-tab[n];l,u=interval(diff)
                paired.append(dict(split=sp,mode=mode,H=h,key=k,contrast=m+'-'+n,delta=diff.mean(),low=l,high=u))
    csvout(pd.DataFrame(paired),'pairs',TMP)
def rank(x,y):
    # Ties in the predicted maximizer use uniform expected correctness and regret.
    b=np.isclose(y,y.max(),atol=1e-6,rtol=0)
    a=np.isclose(x,x.max(),atol=1e-6,rtol=0)
    scores=[]
    for i,j in combinations(range(len(y)),2):
        if abs(y[i]-y[j])<1e-6:continue
        scores.append(.5 if abs(x[i]-x[j])<1e-6 else float((x[i]-x[j])*(y[i]-y[j])>0))
    return dict(top=b[a].mean(),regret=y.max()-y[a].mean(),pairs=len(scores),right=sum(scores),
                tied=a.sum()>1,flat=bool(b.all()),zero=y.max()<1e-6,chance=b.mean())
def ranking():
    rows=[]
    for group,tab in [('action',table('actions').assign(mode='end')),('frontier',table('frontiers').dropna(subset=['branch']))]:
        for (sp,i,t,mode,m),b in tab.groupby(['split','task','t','mode','method']):
            if len(b)<2:continue
            if group=='action':assert len(b)==3
            for score,label in [('area','actual'),('surface','actual_surface'),('evidence','actual_evidence'),('surface','actual_evidence')]:
                if score!='area' and m in 'AB':continue
                x=b[score].fillna(0).to_numpy();y=b[label].to_numpy()
                if not np.isfinite(y).all():continue  # no defensible true ordering for this score
                rows.append(dict(group=group,split=sp,scene=b.scene.iloc[0],task=i,t=t,mode=mode,method=m,
                    score=score,target=label,all_supported=(b.support>0).all(),**rank(x,y)))
    d=pd.DataFrame(rows);csvout(d,'rank_states',TMP)
    summary=[]
    for g,b in d.groupby(['group','split','mode','method','score','target']):
        q=b[~b.flat]
        summary.append(dict(zip(['group','split','mode','method','score','target'],g),states=len(b),n=len(q),zero=b.zero.sum(),
            unsupported=(~b.all_supported).sum(),top=q.top.mean(),chance=q.chance.mean(),top_supported=q[q.all_supported].top.mean(),
            ties=q.tied.sum(),pairwise=ratio(q.right.sum(),q.pairs.sum()),regret=q.regret.mean(),all_regret=b.regret.mean()))
    csvout(pd.DataFrame(summary),'action_ranking')
    a=table('actions')
    z=a.assign(err=abs(a.area-a.actual)).groupby(['split','method','candidate','collision']).agg(
        n=('err','size'),mae=('err','mean'),support=('support','mean'),shift=('pose_error','mean')).reset_index()
    csvout(z,'motion',TMP)
def targets():
    truth=pd.read_csv(ROOT/'results/search_v21/diagnosis.csv',na_values='UNKNOWN').query('method=="M0"')
    a=table('selected')
    a['evidence']=a.evidence.fillna(0)
    seg=a.pivot(index=['split','task','scene','t','V'],columns='method',values=['area','surface','evidence','support'])
    seg.columns=['_'.join(k) for k in seg.columns];seg=seg.reset_index()
    out=[];detail=[]
    for sp,b in seg.groupby('split'):
        for h in [10,25,50,100]:
            d=b.copy()
            d['full']=[t+h<len(np.load(TMP/str(i)/'p.npy')) for i,t in zip(b.task,b.t)]
            for key in ['visible','opportunity','detected','reported']:
                d[key]=[int(((truth.task==i)&(truth[key]>t)&(truth[key]<=t+h)).sum()) for i,t in zip(b.task,b.t)]
            d['H']=h;detail.append(d)
            for label,z in [('all',d),('complete',d[d.full])]:
                for k in ['V','area_A','area_B','area_C','area_D','area_E','surface_C','surface_D','surface_E','evidence_C','evidence_D','evidence_E']:
                    row=dict(split=sp,H=h,sample=label,score=k,n=len(z))
                    for j in ['visible','opportunity','detected','reported']:
                        row[j]=rho(z[k],z[j])
                        row['within_'+j]=rho(z.groupby('task')[k].rank(pct=True),z[j])
                    out.append(row)
    csvout(pd.DataFrame(out),'target_opportunities')
    csvout(pd.concat(detail),'segments',TMP)
if __name__=='__main__':
    quality_summary();prediction();ranking();targets()
