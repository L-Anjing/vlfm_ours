from stats import *
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import quaternion
from matplotlib.colors import ListedColormap
palette=['#126282','#1a9886','#e49528','#a4506a']
plt.rcParams.update({'axes.spines.right':False,'axes.spines.top':False,'axes.grid':True,'grid.alpha':.18,
    'axes.axisbelow':True,'figure.facecolor':'white','font.size':10,'axes.titleweight':'bold','axes.titlelocation':'left'})
def finish(fig,k):
    fig.savefig(ART/(k+'.png'),dpi=175,bbox_inches='tight')
    plt.close(fig)
def worldxz(i,points):
    q=M[i]['start_rotation'];p=np.asarray(points)
    return (np.array(M[i]['start_position'])+quaternion.rotate_vectors(np.quaternion(q[3],*q[:3]),np.c_[-p[:,1],np.zeros(len(p)),-p[:,0]]))[:,[0,2]]
def scene_map(ax,i,diagnosis,d,e):
    nav=np.load(OUT/'gt'/f'{i}.npz')
    z=nav['nav'];x,y=nav['lo'][[0,2]]
    ax.imshow(z,extent=(x,x+z.shape[1]*.05,y+z.shape[0]*.05,y),cmap=ListedColormap(['#f6f5f2','#d8dfdf']),interpolation='nearest')
    trace=rows(d,'search_v2',e)
    c=np.load(OUT/'gt'/f'footprint_{i}.npz')['cells']
    cloud=worldxz(i,np.c_[(c//1000-500)/20,(500-c%1000)/20])
    ax.scatter(*cloud.T,s=.12,c='#78c5c6',alpha=.4,lw=0)
    path=worldxz(i,np.array([r['pose'][:2] for r in trace]))
    ax.plot(*path.T,c='#253749',lw=.85)
    ax.scatter(*path[0],marker='^',s=46,color='white',edgecolors='#243848',zorder=4)
    ax.scatter(*path[-1],marker='X',s=40,color='#1d2537',zorder=4)
    pts=np.array([p for r in trace if r.get('decision') for p in r['decision']['selection']['candidate_xy']])
    if len(pts):ax.scatter(*worldxz(i,pts).T,c='#7942ab',s=.6,lw=0,alpha=.3)
    goals=F['goals_by_category'][Path(M[i]['scene']).name+'_chair']
    for a in goals:
        k=int(a['object_id'])
        if k not in M[i]['reachable_target_ids']:continue
        cat=diagnosis[diagnosis.id==k].cause.iloc[0]
        col={'A':'#d53543','B':'#387fb6','C':'#f58219','reported':'#17a86b','H':'#8a8793'}.get(cat,'#ffd437')
        ax.scatter(*np.array(a['position'])[[0,2]],s=40,c=col,edgecolor='#343338',lw=.55,zorder=5)
    ax.set_title(f"{M[i]['scene_name']}   /   start {i}   /   {sum(diagnosis.cause=='reported')}/{len(diagnosis)}",fontsize=10)
    ax.axis('off')
def main():
    a=load('diagnosis');b=load('action_budget')
    fig,axes=plt.subplots(6,3,figsize=(15,23),layout='constrained')
    for ax,(g,i,d,e) in zip(axes.flat,sorted([x for x in multi() if x[0]=='M0'],key=lambda x:x[1])):
        scene_map(ax,i,a[(a.task==i)&(a.method=='M0')],d,e)
    fig.suptitle('M0   /   Reachable chairs by start   •   last two rows are holdout\nGreen reported    Yellow detected    Orange opportunity    Blue weak    Red never seen    Gray unknown\nStart △   End X    Purple frontiers    Teal surface returns    Gray: start-floor navmesh, other floors projected',fontsize=13)
    finish(fig,'spatial_failure')
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,sp in zip(axes,['main','holdout']):
        r=a[(a.split==sp)&(a.method=='M0')]
        labels=['Reachable','Visible','Opportunity','Detected','Geometry','Associated','Reported']
        vals=r[['id','visible','opportunity','detected','geometry','associated','reported']].count()
        ax.barh(labels,vals,color=['#344358']+['#327b98']*5+['#149a78'])
        ax.invert_yaxis();ax.bar_label(ax.containers[0],padding=4)
        ax.set_xlim(0,len(r)*1.18);ax.set_title('M0   /   '+sp)
    fig.supxlabel('Verified task–instance pairs   •   detections outside opportunity thresholds retained',fontsize=10)
    finish(fig,'funnel')
    for name in ['failure','budget']:
        fig,axes=plt.subplots(1,2,figsize=(10.8,4.5),layout='constrained')
        for ax,sp in zip(axes,['main','holdout']):
            r=a[a.split==sp];u=b[b.split==sp]
            if name=='failure':
                v=pd.crosstab(r.method,r.cause.replace(dict(D='post',E='post',F='post',G='post')))
                v=v.reindex(columns=['A','B','C','post','H','reported'],fill_value=0)
                v.columns=['Unseen','Weak','Miss','After detection','Unknown','Reported']
                colors=['#ce4d57','#327b98','#e7862a','#f8cd5b','#a5a3ad','#289d80']
            else:
                x=u.assign(init_turn=u.initial,turn=u.turns-u.initial,move=u.forward-u.forward_stalled,
                    stopped=u.stop)
                v=x.groupby('method')[['init_turn','turn','move','forward_stalled','stopped','unspent']].mean()
                v.columns=['Init','Turn','Forward','Stalled','STOP','Unused']
                colors=['#a994ce','#28698c','#239a91','#e08f1f','#cf4c55','#e0dedd']
            v.plot.barh(stacked=True,color=colors,ax=ax,legend=False)
            ax.set_title(sp.capitalize());ax.set_ylabel('');ax.set_xlabel('Task–instance pairs' if name=='failure' else 'Mean actions / 500')
        fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1.1),ncol=6,frameon=False)
        finish(fig,name)
    r=load('curves')
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for axs,sp in zip(axes,['main','holdout']):
        t=r[(r.split==sp)&(r.method=='M0')]
        for ax,cols,title in zip(axs[:2],[['visible','detected','reports'],['geometry','new_surface']],['Distinct chairs','Area proxies (m²)']):
            for j,k in enumerate(cols):
                x=t.groupby('step')[k].mean()
                ax.plot(x.index,x,marker='o',label=k,color=palette[j])
            ax.legend(frameon=False);ax.set_title(sp+' / '+title);ax.set_xlabel('Action budget')
        for j,(g,u) in enumerate(r[r.split==sp].groupby('method')):
            x=u.groupby('meters').reports.mean()
            axs[2].plot(x.index,x,marker='.',label=g,color=palette[j])
        axs[2].set_title('Unique reports vs distance');axs[2].legend(frameon=False);axs[2].set_xlabel('Meters (episodes reaching distance)')
    finish(fig,'discovery')
    s=load('segments')
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,sp in zip(axes,['main','holdout']):
        v=s[(s.split==sp)&(s.method=='M0')]
        for j,(w,z) in enumerate(v.groupby('window')):
            rank=z.groupby('task').V.rank(pct=True)
            x=(z.reports>0).groupby(np.ceil(rank*3)).mean()
            ax.plot(x.index,x,'o-',color=palette[j],label=f'{w} actions')
        ax.set_xticks([1,2,3],['Low','Mid','High']);ax.set_title('M0 / '+sp);ax.legend(frameon=False)
        ax.set_ylabel('P(new report within window)');ax.set_xlabel('Within-task semantic value tertile')
    finish(fig,'semantic')
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    q=pd.read_csv(ART/'evidence_analysis.csv',na_values='UNKNOWN')
    v=load('voxel_density')
    for j,sp in enumerate(['main','holdout']):
        r=q[(q.split==sp)&(q.method=='M0')&(q.term=='q')&(q['mode']=='view')&(q.n>=15)]
        axes[0].plot(r.lower+.05,r.rate,'o-',color=palette[j],label=sp)
        p=v[v.split==sp].groupby('band').sum(numeric_only=True)
        axes[1].plot(.2*p.index+.1,p.gt_remaining/p.area,'o-',color=palette[j],label=sp)
    for ax in axes:ax.legend(frameon=False)
    axes[0].set(xlabel='Mean Q (bins with ≥15 views)',ylabel='Detection rate');axes[0].set_title('M0 / Pose-deduplicated')
    axes[1].set(xlabel='Frozen accumulated E',ylabel='Unreported chair surface fraction');axes[1].set_title('M0 / Observed surface voxels')
    finish(fig,'evidence')
if __name__=='__main__':main()
