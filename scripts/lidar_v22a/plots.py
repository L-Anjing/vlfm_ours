"""Small, reproducible figures. Each panel shows main and holdout separately."""
from summary import *
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.17,
                     'axes.axisbelow':True,'figure.facecolor':'#fafbfa','axes.facecolor':'#fafbfa',
                     'font.size':10,'axes.titlelocation':'left','axes.titleweight':'bold'})
colors=['#74869c','#ed9837','#7085b6','#21778d','#148264']
names=['RGB-D BEV','LiDAR BEV','RGB-D 3D','LiDAR 3D','Fused 3D']
def read_csv(key):return pd.read_csv(DEST/(key+'.csv'),na_values='UNKNOWN')
def finish(fig,title,foot,key):
    fig.suptitle(title,x=.06,y=.99,ha='left',size=16,weight='bold',color='#102f48')
    fig.text(.06,.02,foot,color='#40586a',size=10)
    fig.tight_layout(rect=[.04,.065,.98,.93],w_pad=2,h_pad=2)
    fig.savefig(DEST/(key+'.png'),dpi=170)
    plt.close(fig)
def figures():
    q=read_csv('prediction');c=read_csv('metrics');r=read_csv('action_ranking')
    fig,axs=plt.subplots(1,2,figsize=(12,5))
    for sp,col in [('main',colors[3]),('holdout',colors[1])]:
        d=q[(q.split==sp)&(q.method=='B')&(q['mode']=='end')]
        axs[0].plot(range(5),d.lookahead,'o-',label=sp,color=col)
        a=c[c.split==sp].iloc[0]
        axs[1].plot(range(6),[a['early_fraction'] if h==1 else a[f'lead{h}'] for h in [1,5,10,25,50,100]],'o-',label=sp,color=col)
    for j,ax in enumerate(axs):
        ax.set_xticks(range(5+j),[1,5,10,25,50,100][:5+j]);ax.set_ylim(0,.8)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlabel(['Future pose horizon (actions)','Minimum lead (actions)'][j])
        ax.legend(frameon=False)
        ax.set_title(['Future new surface already in frozen LiDAR map','Share of all first-seen camera voxels'][j])
    finish(fig,'How early does LiDAR see a camera surface?','10 cm surface voxels. Camera-only voxels stay in the denominator. Each episode starts with empty maps.','lookahead')
    fig,axes=plt.subplots(2,3,figsize=(13,7.5))
    for row,sp in enumerate(['main','holdout']):
        for j,(key,title) in enumerate([('vis_iou','Visible area IoU'),('new_iou','New area IoU'),('mae','New area MAE (m²)')]):
            ax=axes[row,j]
            for m,name,col in zip(METHODS,names,colors):
                d=q[(q.split==sp)&(q.method==m)&(q['mode']=='end')]
                ax.plot(range(5),d[key],'.-',color=col,label=name,lw=2)
            ax.set_xticks(range(5),HORIZONS)
            ax.set_ylim(bottom=0)
            ax.set_title(sp.capitalize()+'   /   '+title)
            if j==0 and row==1:ax.legend(ncol=2,fontsize=8,frameon=False)
            if row:ax.set_xlabel('Actions ahead')
    finish(fig,'Conditional prediction at the real future pose','Each forecast uses only current geometry. Unsupported areas earn no credit. Empty unions are undefined.','prediction')
    fig,axes=plt.subplots(1,2,figsize=(11,5))
    for ax,sp in zip(axes,['main','holdout']):
        a=r[(r.split==sp)&(r.score=='area')&(r.group=='action')].set_index('method').loc[list(METHODS)]
        bars=ax.barh(names,a.top,color=colors)
        ax.bar_label(bars,labels=[f'{n:.1%}' for n in a.top],padding=4)
        ax.axvline(a.chance.iloc[0],ls='--',color='#254962',lw=1)
        ax.set_xlim(0,.83);ax.invert_yaxis();ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_title(sp.capitalize()+'   /   '+str(a.n.iloc[0])+' informative states')
        ax.set_xlabel('Top-1 accuracy')
    finish(fig,'Which action gains the most new camera area?','Three branches per state. Prediction ties share credit. Dashed lines show random selection. Flat outcomes excluded.','ranking')
if __name__=='__main__':figures()
