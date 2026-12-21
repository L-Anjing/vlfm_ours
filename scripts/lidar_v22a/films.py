"""Short films rendered from the measured RGB, LiDAR packets, actions and branch prefixes."""
from summary import *
from PIL import Image,ImageDraw,ImageFont
from imageio_ffmpeg import write_frames
from functools import lru_cache

BG='#101b29';WHITE='#f2f6f6';TEXT='#b2c6d5';MINT='#56e4ba';GOLD='#ffcd63'
GREY=(92,109,126);Y=(246,192,78);BLUE=(62,157,247);RED=(255,96,92);GREEN=(50,219,154);DARK=(15,25,37)
@lru_cache(None)
def font(n,b):
    return ImageFont.truetype('/usr/share/fonts/truetype/lato/Lato-'+('Bold' if b else 'Regular')+'.ttf',n)
def txt(img,x,y,label,size=24,col=WHITE,bold=False):
    ImageDraw.Draw(img).text((x,y),str(label),font=font(size,bold),fill=col,anchor='lt')
def page(section,title,tag,notes):
    f=Image.new('RGB',(1440,864),BG)
    txt(f,36,23,'V2.2-A    /    HM3D      +      MID-360-LIKE SIMULATED LIDAR         /         '+section,18,MINT,True)
    txt(f,36,59,title,37,WHITE,True);txt(f,1100,68,tag,22,GOLD,True)
    ImageDraw.Draw(f).line((36,116,1404,116),fill='#425568',width=2)
    txt(f,36,818,notes,21,TEXT)
    return f
def panel(f,x,y,title,pix,w,h):
    txt(f,x,y,title,21,WHITE,True)
    f.paste(Image.fromarray(pix).resize((w,h),Image.Resampling.BILINEAR),(x,y+32))
def legend(f,x,y,items):
    for name,c in items:
        ImageDraw.Draw(f).ellipse((x,y,x+15,y+15),fill=c)
        txt(f,x+23,y-3,name,20,TEXT);x+=font(20,False).getlength(name)+57

class Frame:
    def __init__(self,i):
        self.path=TMP/str(i);self.i=i
        self.p=np.load(self.path/'p.npy')
        self.depth=np.load(self.path/'d.npy',mmap_mode='r')
        self.rgb=np.load(self.path/'rgb.npy',mmap_mode='r')
        self.laser=np.load(self.path/'laser.npz')
        self.ref=paths(self.depth[:135],self.p)
        self.cg=Grid();self.lg=Grid()
        self.cam=First();self.lid=First();self.t=-1
    def step(self,t):
        assert t>=self.t
        for j in range(self.t+1,t+1):
            base=self.p[j];o,x,h=S.rays(self.laser['arr_'+str(j)],j,base)
            a,b,v=self.lg.update(o,x,h,j,base[2,3]);self.lid.update(a,v,j)
            self.xyz=x[h]
            u,_=self.cg.observe(self.depth[j],base,j)
            self.cam.update(u.bev,u.hit,j)
        self.t=t;self.base=self.p[t];return self
    def new(self,a):return a[self.cam.bev[a]==0]
    def canvas(self,w,h,scale=34,origin=None,kind='both',goal=None,area=None,layers=(),points=None,value=None):
        xy=self.base[:2,3] if origin is None else origin
        x,y=np.rint(xy*20).astype(int)
        u=np.rint(1024+x-(np.arange(h)-h/2)*20/scale).astype(int)
        v=np.rint(1024-y+(np.arange(w)-w/2)*20/scale).astype(int)
        ids=u[:,None]*2048+v
        a=np.full((h,w,3),GREY,np.uint8)
        l=self.lid.bev[ids]>0;c=self.cam.bev[ids]>0
        if kind=='both':a[l]=Y;a[c]=BLUE
        else:a[l]=(216,229,226)
        if kind=='diff':a[l]=(144,161,169);a[c]=(90,111,127)
        cells=ids[l]
        if len(cells):
            cc=self.lg.cells(cells,2)[0][:,0]>0
            a[np.nonzero(l)[0][cc],np.nonzero(l)[1][cc]]=DARK
        if value is not None:
            raw=value[(u-524)[:,None],v-524]
            cm=cv2.applyColorMap(np.clip(raw*1000,0,255).astype('uint8'),cv2.COLORMAP_INFERNO)[:,:,::-1]
            a[raw>0]=cm[raw>0]
        def pixel(q):
            return tuple(np.rint([w/2-(q[1]-xy[1])*scale,h/2-(q[0]-xy[0])*scale]).astype(int))
        if area is not None:
            pred,actual=area
            layers=[(pred,RED),(actual,BLUE),(np.intersect1d(pred,actual),GREEN)]
        for ind,color in layers:
            x0=np.rint(h/2-(ind//2048-1024-xy[0]*20)*scale/20).astype(int)
            y0=np.rint(w/2+(ind%2048-1024+xy[1]*20)*scale/20).astype(int)
            valid=(x0>=0)&(x0<h-1)&(y0>=0)&(y0<w-1)
            for s in range(2):
                for k in range(2):a[x0[valid]+s,y0[valid]+k]=color
        cv2.polylines(a,[np.asarray([pixel(p[:2,3]) for p in self.p[:self.t+1]])],False,(244,240,253),2,cv2.LINE_AA)
        def arrow(p,color,angle):
            start=p[:2,3];z=p[:2,0]
            cv2.circle(a,pixel(start),7,DARK,-1)
            cv2.circle(a,pixel(start),5,color,-1)
            cv2.arrowedLine(a,pixel(start),pixel(start+.68*z),color,3,cv2.LINE_AA,tipLength=.32)
            if angle:
                for m in [-1,1]:
                    v=tf(yaw=np.deg2rad(m*39.5))[:2,:2]@z
                    cv2.line(a,pixel(start),pixel(start+v*3.5),GREEN,2,cv2.LINE_AA)
        arrow(self.base,RED,goal is None)
        if goal is not None:arrow(goal,(255,248,178),True)
        if points is not None:
            for j,pt in enumerate(points):
                pt=pixel(pt);cv2.circle(a,pt,11,DARK,-1)
                cv2.putText(a,str(j+1),(pt[0]-5,pt[1]+5),cv2.FONT_HERSHEY_SIMPLEX,.47,Y,1,cv2.LINE_AA)
        cv2.line(a,(15,h-16),(15+round(scale),h-16),WHITE_RGB,3)
        cv2.putText(a,'1 m',(20+round(scale),h-11),cv2.FONT_HERSHEY_SIMPLEX,.45,WHITE_RGB,1,cv2.LINE_AA)
        return a

WHITE_RGB=(255,255,255)
def cloud(obj):
    q=tf(yaw=.041*obj.t)[:3,:3]
    x,y,z=((obj.xyz-obj.base[:3,3])@q).T
    a=np.full((288,441,3),(21,37,51),np.uint8)
    u=np.rint(220+y*27).astype(int);v=np.rint(175+(x*.42-z*.88)*27).astype(int)
    ok=(u>=0)&(u<440)&(v>=0)&(v<287)
    color=cv2.applyColorMap(np.clip(z*63+27,0,255).astype('uint8'),cv2.COLORMAP_TURBO)[:,0,::-1]
    a[v[ok],u[ok]]=color[ok];a[v[ok]+1,u[ok]]=color[ok]
    cv2.circle(a,(220,157),4,RED,-1)
    return a
def mapping():
    obj=Frame(0)
    for t in range(90):
        obj.step(t);z=obj.depth[t]
        f=page('01    MAPPING','What the camera has not seen yet',f'Task 0     /     Step {t:03d}','One scan per action state.  The perspective of the point cloud rotates independently of the robot.')
        panel(f,36,144,'Original RGB',obj.rgb[t],396,297)
        cm=cv2.applyColorMap(np.clip(z*50,0,255).astype('uint8'),cv2.COLORMAP_TURBO)[:,:,::-1].copy()
        cm[(z<=.5)|(z>=5)]=DARK
        panel(f,36,493,'Depth     /     0.5 – 5 m',cm,386,288)
        panel(f,455,144,'Current 3D returns     /     height',cloud(obj),441,297)
        panel(f,455,493,'Physical BEV     /     5 cm',obj.canvas(441,288,22,kind='lidar'),441,288)
        panel(f,919,144,'Camera history and LiDAR coverage',obj.canvas(484,474,29),484,474)
        legend(f,922,682,[('LiDAR only',Y),('Camera',BLUE),('Agent',RED)])
        mask=obj.lid.bev>0
        txt(f,920,743,'LiDAR only    %.2f m²'%(np.sum(mask&(obj.cam.bev==0))*.0025),30,GOLD,True)
        yield f,2 if t<12 else 1
def prediction_film():
    for i,h in [(0,5),(3,10),(9,25)]:
        obj=Frame(i)
        for t in range(0,60):
            obj.step(t);q=obj.p[t+h];v=obj.lg.cast(q,2);true=obj.ref[t+h]
            a=obj.new(v.bev);b=obj.new(true.bev)
            f=page('02    FROZEN GEOMETRY','Future camera footprint   /   +%d steps'%h,f'Task {i}     /     {t:03d} → {t+h:03d}','The future pose is supplied for evaluation. Only the map at the current step is queried. Gray regions have no LiDAR support.')
            panel(f,36,141,'Current RGB',obj.rgb[t],370,278)
            panel(f,36,472,'Future RGB   /   evaluation only',obj.rgb[t+h],370,278)
            org=(obj.base[:2,3]+q[:2,3])/2
            panel(f,429,141,'Frozen LiDAR    /    predicted field of view',obj.canvas(475,455,35,origin=org,kind='lidar',goal=q,layers=[(v.bev,(85,176,181)),(a,Y)]),475,455)
            panel(f,927,141,'New area    /    prediction vs. measurement',obj.canvas(475,455,35,origin=org,kind='diff',goal=q,area=(a,b)),475,455)
            legend(f,430,661,[('Predicted new',Y),('Match',GREEN),('Excess',RED),('Missed',BLUE)])
            score=iou(a,b)
            text='—' if not np.isfinite(score) else f'{score:.2f}'
            for j,(k,val) in enumerate([('PREDICTED',('%.2f m²'%(len(a)*.0025)) if v.support else 'Unknown'),('MEASURED','%.2f m²'%(len(b)*.0025)),('NEW IoU',text),('SUPPORTED RAYS',f'{v.support:.0%}')]):
                txt(f,430+j*245,717,k,17,TEXT);txt(f,430+j*245,748,val,29,MINT,True)
            yield f,1
def actions():
    for i,t in [(0,0),(0,5),(3,50),(3,75),(9,25),(15,5)]:
        ob=Frame(i).step(t);g=Grid()
        al=np.load(ob.path/'actions.npz')
        f=page('03    ACTION BRANCHES','Three actions from one state',f'Task {i}     /     Step {t:03d}','Top row shows the real branch RGB. Colored footprints compare LiDAR predictions with measured new area. No branch is fed back.')
        ps=[];actual=[];labels=['Forward','Turn left','Turn right']
        for j,p in enumerate(action_poses(ob.base)):
            v=ob.lg.cast(p,2);u=ob.cg.cast(p,2)
            y=g.observe(al[f'd{t}_{j}'],al[f'p{t}_{j}'],t)[0]
            a,b=ob.new(v.bev),ob.new(y.bev);ps.append(len(a));actual.append(len(b))
            x=36+j*462
            panel(f,x,132,labels[j]+('   /   collision' if al[f'c{t}_{j}'] else ''),al[f'r{t}_{j}'],420,248)
            f.paste(Image.fromarray(ob.canvas(420,232,31,kind='diff',goal=p,area=(a,b))),(x,423))
            txt(f,x,670,'RGB-D   %.2f      LiDAR   %.2f      Actual   %.2f'%(len(ob.new(u.bev))*.0025,len(a)*.0025,len(b)*.0025),20)
        txt(f,36,718,'Predicted best    '+('Tie' if ps.count(max(ps))>1 else labels[np.argmax(ps)]),27,GOLD,True)
        txt(f,493,718,'Actual best    '+labels[np.argmax(actual)],27,MINT,True)
        legend(f,36,779,[('New area in m²',WHITE_RGB),('Match',GREEN),('Excess',RED),('Missed',BLUE)])
        yield f,29
def frontiers():
    for i,t in [(3,12),(0,75)]:
        ob=Frame(i).step(t);p=ob.base
        points=traj(i)[1][t]['decision']['selection']['candidate_xy']
        table0=pd.read_csv(ob.path/'frontiers.csv')
        b=table0.query('method=="B" and mode=="path" and branch==branch')
        best=int(b.loc[b.area.idxmax(),'candidate']);hit=int(b.loc[b.actual.idxmax(),'candidate'])
        val=np.load(ob.path/f'value{t}.npz')['v']
        for row in b.itertuples():
            with np.load(ob.path/f'branch{int(row.branch)}.npz') as br:
                poses=br['p'];views=paths(br['d'],poses);rgb=br['rgb']
            approx=approach(p,points[row.candidate])
            a=ob.new(np.unique(np.concatenate([ob.lg.cast(q,2).bev for q in approx])))
            assert abs(len(a)*.0025-row.area)<.001
            for k in range(len(poses)):
                actual=ob.new(np.unique(np.concatenate([v.bev for v in views[:k+1]])))
                f=page('04    FRONTIER REPLAY','Frontier #%d    /    %s'%(row.candidate+1,'correct top choice' if best==hit else 'ranking error'),f'Task {i}    /    Branch +{k+1:02d}','Numbers identify original frontiers. Only the listed candidates were branched. Prediction uses a straight approach; actual path uses PointNav.')
                panel(f,36,140,'Original VLFM value map',ob.canvas(433,346,28,kind='lidar',points=points,value=val),433,346)
                panel(f,492,140,'Predicted path coverage',ob.canvas(433,346,28,kind='lidar',points=points,goal=approx[-1],layers=[(a,Y)]),433,346)
                panel(f,948,140,'Measured path coverage',ob.canvas(433,346,28,kind='diff',points=points,goal=poses[k],layers=[(actual,GREEN)]),433,346)
                panel(f,36,543,'Actual RGB   /   +%d'% (k+1),rgb[k],303,225)
                txt(f,392,557,'FRONTIER            FORECAST          ACTUAL AT +25',19,TEXT,True)
                for n,s in enumerate(b.itertuples()):
                    txt(f,392,608+52*n,f'#{s.candidate+1}',26,GOLD if s.candidate==row.candidate else WHITE,True)
                    txt(f,560,608+52*n,'%.2f m²'%s.area,25)
                    txt(f,739,608+52*n,'%.2f m²'%s.actual,25)
                txt(f,951,597,'Forecast best      #%d'%(best+1),27,GOLD,True)
                txt(f,951,652,'Actual best          #%d'%(hit+1),27,MINT,True)
                txt(f,951,716,'Measured so far     %.2f m²'%(len(actual)*.0025),22)
                yield f,1 if k<24 else 8
def export(name,seq):
    path=DEST/(name+'.mp4')
    w=write_frames(str(path),(1440,864),fps=8,codec='libx264',quality=7,macro_block_size=16)
    w.send(None);n=0
    try:
        for img,repeat in seq:
            if n==0:img.resize((864,518)).save(TMP/(name+'.png'))
            for k in range(repeat):w.send(np.asarray(img));n+=1
    finally:w.close()
    cap=cv2.VideoCapture(str(path));cnt=0
    while cap.read()[0]:cnt+=1
    cap.release();assert cnt==n>0
    print('VIDEO',name,n,flush=True)
if __name__=='__main__':
    for k,fn in [('mapping',mapping),('prediction',prediction_film),('actions',actions),('frontier',frontiers)]:
        if len(sys.argv)==1 or k in sys.argv:export(k,fn())
