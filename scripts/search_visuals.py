"""One synchronized map comparison and a few checked, offline trajectory replays."""
import csv
import gzip
import json
import cv2
import numpy as np
import yaml
from matplotlib import pyplot as plt
from imageio_ffmpeg import write_frames
from search_truth import checked_render, OfflineRenderer, FIX, OUT, episode_for, patches, pose_at
from run_search import ART


def panel(src):
    with np.load(src) as a:
        row=json.loads(str(a['meta']))
        rank=row['rank']
        path=a['path']
        def pixels(points):
            xy=np.asarray(points)
            return 500-20*xy[:,1],500+20*xy[:,0]
        x,y=pixels(path)
        u,v=pixels(rank['xy'])
        occ=np.where(a['occupancy'],0,np.where(a['known'],1,.55))
        yy,xx=np.nonzero(a['known'])
        left,right=min(xx.min(),min(u))-15,max(xx.max(),max(u))+15
        bottom,top=min(yy.min(),min(v))-15,max(yy.max(),max(v))+15
        size=max(right-left,top-bottom)/2
        cx,cy=(left+right)/2,(bottom+top)/2
        fig,axes=plt.subplots(2,3,figsize=(13,9.4),layout='constrained')
        for ax,(title,img,cmap,upper) in zip(axes.flat,[
            ('Camera at decision',a['rgb'],None,None),('Occupancy and frontiers',occ,'gray',1),
            ('Original semantic value',a['value'],'magma',None),('Current quality Q',a['q'],'viridis',1),
            ('Search evidence E',a['e'],'viridis',1),('Remaining search 1 − E',1-a['e'],'viridis',1)]):
            ax.set_title(title,loc='left',weight='bold')
            ax.axis('off')
            if cmap is None:
                ax.imshow(img)
                continue
            im=ax.imshow(img,cmap=cmap,origin='lower',vmin=0,vmax=upper,interpolation='nearest')
            if cmap!='gray':fig.colorbar(im,ax=ax,fraction=.042,pad=.01)
            ax.plot(x,y,color='#00dafa',lw=1.5)
            ax.plot(x[-1],y[-1],'o',color='#00dafa',mec='black')
            ax.scatter(u,v,c='white',edgecolor='black',s=25)
            for key,color,marker in [('original','#ff7042','X'),('actual','#39f295','*')]:
                i=rank[key]
                ax.scatter(u[i],v[i],c=color,marker=marker,edgecolor='black',s=180)
            ax.set(xlim=(cx-size,cx+size),ylim=(cy-size,cy+size))
        fig.suptitle(f"Normal  /  {src.parent.name}  /  task {row['episode'].split('::')[-1]}  /  step {row['step']}     •     Orange X = original    Green star = executed    Cyan = trajectory")
        fig.savefig(ART/'frontiers.png',dpi=155)
        plt.close(fig)


def clip(item,name,renderer,fixture):
    group=item['group']
    d=OUT/'normal'/group
    dst=ART/(name+'.mp4')
    if dst.exists():raise FileExistsError(dst)
    writer=write_frames(str(dst),(1088,576),fps=8,codec='libx264',quality=7,macro_block_size=16)
    writer.send(None)
    path=[]
    bad=0
    try:
        for row,samples,maps,r,c in patches(d):
            if row['episode'].split('::')[-1]!=item['episode']:continue
            ep=episode_for(row['episode'],fixture)
            obs,aligned,_=checked_render(renderer,ep,pose_at(row,renderer.sensor['position'][1]),samples)
            rgb=obs['rgb_eval'][...,:3]
            canvas=np.full((576,1088,3),(16,25,40),np.uint8)
            def label(s,x,y,k=.55):
                cv2.putText(canvas,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,k,(235,244,255),1,cv2.LINE_AA)
            if aligned:canvas[48:528,:640]=rgb
            else:
                bad+=1
                label('Unverified replay pose',120,260)
            label(f"Normal   |   {group}   |   task {item['episode']}   |   {item['target']}   |   step {row['step']}   |   {row['mode']}",16,30,.66)
            label('Current Q',654,32)
            label('Prior E (common acc.)',870,32)
            for i,layer in enumerate(maps):
                tile=cv2.applyColorMap(layer,cv2.COLORMAP_VIRIDIS)[:,:,::-1]
                canvas[48:249,654+i*217:855+i*217]=tile[::-1]
            x,y,yaw=row['pose']
            path.append([x,y])
            def uv(p):return (862-round(p[1]*9),392-round(p[0]*9))
            cv2.polylines(canvas,[np.array(list(map(uv,path)),np.int32)],False,(70,216,238),2)
            cv2.circle(canvas,uv(path[-1]),4,(250,250,250),-1)
            rank=row.get('rank')
            if rank:
                for p in rank['xy']:cv2.circle(canvas,uv(p),3,(170,170,170),-1)
                for k,color,radius in [('original',(255,115,65),9),('actual',(66,245,140),5)]:
                    cv2.circle(canvas,uv(rank['xy'][rank[k]]),radius,color,2)
            label('Path   /   orange: original   green: executed',654,520,.5)
            label(f"{row['status']}    |    travel {row['distance']:.1f} m    |    new evidence {row['delta']:.3f} m2    |    offline RGB replay",16,558)
            writer.send(canvas)
    finally:writer.close()
    cap=cv2.VideoCapture(str(dst))
    n=0
    while cap.read()[0]:n+=1
    cap.release()
    assert n==len(path)==int(item['steps'])
    print('checked',name,group,item['episode'],n,'unaligned',bad,flush=True)


def main():
    rows=[x for x in csv.DictReader((ART/'episodes.csv').open()) if x['stage']=='normal' and x['group'] in 'BCDEF']
    events=[OUT/'normal'/g/'event.npz' for g in 'FEDCB' if (OUT/'normal'/g/'event.npz').exists()]
    if events:panel(events[0])
    examples={}
    for name,condition in [('win',lambda x:x['outcome']=='1'),('loss',lambda x:x['outcome']=='-1'),
            ('frontier',lambda x:int(x['selected_changes'])>0 and x['outcome']=='0'),
            ('low_quality',lambda x:x['failure']=='low_Q_no_verified_hit')]:
        options=[x for x in rows if condition(x) and x['episode'] not in [v['episode'] for v in examples.values()]]
        if options:examples[name]=max(options,key=lambda x:(int(x['selected_changes'])>0,int(x['changed_actions']),float(x['spl'])))
    fixture=json.load(gzip.open(FIX))
    renderer=OfflineRenderer(yaml.safe_load((OUT/'normal/A/hydra/.hydra/config.yaml').read_text()))
    try:
        for name,item in examples.items():clip(item,name,renderer,fixture)
    finally:renderer.close()


if __name__=='__main__':main()
