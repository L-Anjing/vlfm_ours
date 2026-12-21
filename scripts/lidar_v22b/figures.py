from study import *
import matplotlib.pyplot as plt
import matplotlib as mpl
colors=dict(zip(groups,['#687684','#172739','#c97022','#176687','#00856c','#be424b','#768735','#773f90','#965537']))
mpl.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#ccd4da','font.size':10,'axes.titleweight':'bold','text.color':'#162a38','axes.labelcolor':'#445568'})
def render():
    df=pd.read_csv(dest/'episodes.csv')
    for k,title in [('report','Unique verified reports'),('exposure','Effective opportunities')]:
        fig,axes=plt.subplots(2,3,figsize=(13,7),sharex=True,sharey='row',layout='constrained')
        for row,split in enumerate(['main','holdout']):
            b=df[df.split==split]
            for col,members in enumerate(['BCDE','BFGH','ABI']):
                ax=axes[row,col];ax.grid(axis='y',alpha=.23)
                for g in members:
                    series=[]
                    for i in b[b.method==g].task:
                        a=read(path(i,g)/'gt.json')['first'][k]
                        series.append(np.cumsum(np.bincount(list(a.values()),minlength=500)))
                    y=np.mean(series,0)
                    ax.step(np.arange(1,501),y,where='post',label=f'{g}   {y[-1]:.2f}',color=colors[g],ls='--' if g in 'AHF' else '-',lw=1.8)
                if not col:ax.set_ylabel(split.upper()+'   /   mean instances')
                if not row:ax.set_title(['Geometric assistance','Search memory','Controls'][col],loc='left')
                else:ax.set_xlabel('Actions')
                ax.legend(frameon=False,loc='lower right',fontsize=9)
        fig.suptitle(title+'   /   Fixed 500-action budget',fontsize=16,fontweight='bold')
        fig.savefig(dest/('discovery.png' if k=='report' else 'exposure.png'),dpi=155);plt.close(fig)
    fig,ax=plt.subplots(2,4,figsize=(14,7),layout='constrained')
    for n,(m,label) in enumerate([('repeated_effective','No E improvement (%)'),('backtrack','Reverse travel (m)'),('redundant_search_distance_m','Long stall proxy (m)'),('coverage','Camera coverage (m²)')]):
        for row,split in enumerate(['main','holdout']):
            a=ax[row,n];a.grid(axis='y',alpha=.18);a.set_axisbelow(True)
            v=df[df.split==split].groupby('method')[m].mean().reindex(list(groups))*(100 if n==0 else 1)
            a.bar(list(groups),v,color=list(colors.values()),width=.68)
            if not row:a.set_title(label,loc='left',fontsize=11)
            if not n:a.set_ylabel(split.upper())
            for j,x in enumerate(v):a.text(j,x,f'{x:.2f}' if n==2 else f'{x:.0f}',ha='center',va='bottom',fontsize=8)
            a.set_ylim(0,max(v.max()*1.18,.1))
    fig.suptitle('Observation and path diagnostics   /   Reverse travel can include necessary transit',fontsize=15,fontweight='bold')
    fig.savefig(dest/'repetition.png',dpi=155);plt.close(fig)
    fig,ax=plt.subplots(3,3,figsize=(12,11),sharex=True,sharey=True,layout='constrained')
    for j,g in enumerate(groups):
        a=ax.flat[j];p=path(3,g)
        vec=np.array([x['pose'][:2] for x in lines(p,'search_v2')]);x,y=-vec[:,1],vec[:,0]
        gt=read(p/'gt.json');reports=list(gt['first']['report'].values())
        a.set_aspect('equal',adjustable='box');a.grid(alpha=.19)
        a.plot(x,y,color=colors[g],lw=1.3,alpha=.83);a.scatter(x[0],y[0],s=40,c='#172739',marker='s')
        a.scatter(x[-1],y[-1],s=45,c='#b33131',marker='X',zorder=5)
        a.scatter(x[reports],y[reports],s=48,c='#ef9c2c',edgecolor='#672b1d',zorder=4)
        a.set_title(f'{g}    /    {len(x)} steps    /    {sum(gt["path"]):.1f} m',loc='left',fontsize=10)
    fig.suptitle('Main task 3   /   Start (square), end (x), first verified reports (orange)   /   metres',fontsize=14)
    fig.savefig(dest/'trajectory.png',dpi=155);plt.close(fig)
if __name__=='__main__':render()
