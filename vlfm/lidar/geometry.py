"""Map and visibility queries. No simulator, evaluator, semantics or trajectory access."""
from .sensor import *
import ctypes as ct
from pathlib import Path
import cv2,time
from functools import lru_cache
from vlfm.search_v2.surface_evidence import quality_from_geometry
P=ct.c_void_p
I=ct.c_int
@lru_cache(None)
def lib():
    api=ct.CDLL(str(Path(__file__).resolve().parents[2]/'runtime/lidar_v22a/grid.so'))
    for name,args,ret in [('create',[],P),('destroy',[P],None),('readcells',[P,I,I,P,P,P],None),
        ('integrate2',[P,I,P,P,P,I,P,P],I),('integrate3',[P,I,P,P,P,P],None),
        ('predict',[P,P,I,I,P,P,P,P,P],I)]:
        fn=getattr(api,name);fn.argtypes=args;fn.restype=ret
    return api

def addr(a):return a.ctypes.data

def center(ids):
    return (np.stack([ids>>18,(ids>>8)&1023,ids&255],1)-[511.5,511.5,63.5])*.1
def flat3(pts):
    x,y,z=(np.floor(pts*10).astype('i')+[512,512,64]).T
    if np.any((x<0)|(x>=1024)|(y<0)|(y>=1024)|(z<0)|(z>=256)):raise ValueError('outside volume')
    return ((x*1024+y)*256+z).astype('i')
def flat2(pts):
    x,y=np.floor(pts[:,:2]*20+.5).astype('i').T
    if np.any((x< -1024)|(x>=1024)|(y<=-1024)|(y>1024)):raise ValueError('outside BEV')
    return (1024+x)*2048+(1024-y)

@dataclass
class View:
    bev:np.ndarray
    surf:np.ndarray
    hit:np.ndarray
    depth:np.ndarray
    @property
    def support(self):return (self.hit!=-1).mean()

class Grid:
    def __init__(self):
        self._lib=lib()
        self.ptr=self._lib.create()
        self.buf=np.empty(2048**2,'i')
        self.times=[]
    def reset(self):
        self._lib.destroy(self.ptr);self.ptr=self._lib.create();self.times.clear()
    def __del__(self):
        if getattr(self,'ptr',None):self._lib.destroy(self.ptr)
    def cells(self,ids,dim):
        a=np.ascontiguousarray(ids,'i')
        if dim not in (2,3) or np.any((a<0)|(a>=(2048**2 if dim==2 else 2**28))):raise ValueError('cell outside map')
        out=np.empty((len(a),2),np.uint16);last=np.empty(len(a),'i')
        self._lib.readcells(self.ptr,dim,len(a),addr(a),addr(out),addr(last))
        return out,last
    def navigable(self,ids):
        mask=np.zeros((2048,2048),np.uint8)
        c,_=self.cells(ids,2)
        mask.flat[ids[c[:,0]>0]]=1
        dil=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
        return ids[(dil.ravel()[ids]==0)&(c[:,1]>0)]
    def update(self,o,p,hit,t,floor=0.):
        p=np.ascontiguousarray(p,'d');o=np.ascontiguousarray(o,'d')
        hit=np.ascontiguousarray(hit,'uint8')
        n=len(p)
        if p.shape!=(n,3) or o.shape!=(3,) or hit.shape!=(n,) or not np.isfinite(p).all() or not np.isfinite(o).all():
            raise ValueError('malformed rays')
        # Independent physical slab relative to the current base, no inflated hits.
        bp=p.copy();bp[:,2]-=floor
        bo=o.copy();bo[2]=round(bo[2]-floor,6)
        if not .12<=bo[2]<=.88:raise ValueError('sensor outside obstacle slab')
        ends=np.empty(n,'i');vox=np.empty(n,'i')
        a=time.perf_counter()
        size=self._lib.integrate2(self.ptr,n,addr(bo),addr(bp),addr(hit),t,addr(self.buf),addr(ends))
        b=time.perf_counter()
        self._lib.integrate3(self.ptr,n,addr(o),addr(p),addr(hit),addr(vox))
        self.times.append(((b-a)*1e3,(time.perf_counter()-b)*1e3))
        return self.buf[:size].copy(),ends,vox
    def observe(self,d,base,t):
        o,p,ok=camera_cloud(d,base,4)
        area,ends,v=self.update(o,p,np.ones(len(p),bool),t,base[2,3])
        hits=np.full(d.size,-1,'i');hits[ok]=v
        return View(area,np.unique(v[v>=0]),hits,d.ravel()),ends
    def cast(self,base,dim=3,other=None):
        if dim not in (2,3) or base.shape!=(4,4) or not np.isfinite(base).all():raise ValueError('invalid camera query')
        cam=base@T_CAMERA
        o=np.ascontiguousarray(cam[:3,3])
        p=np.ascontiguousarray(transform(cam,BEAMS[dim]))
        hits=np.empty(len(p),'i');depth=np.empty(len(p),'f')
        size=self._lib.predict(self.ptr,None if other is None else other.ptr,dim,len(p),
            addr(o),addr(p),addr(self.buf),addr(hits),addr(depth))
        surf=np.unique(hits[hits>=0]) if dim==3 else np.empty(0,'i')
        return View(self.buf[:size].copy(),surf,hits,depth)

BEAMS={3:camera_directions(4)*5,2:np.stack([np.full(320,5.),(319.5-np.arange(1,640,2))*5/FX,np.zeros(320)],1)}
def quality(ids,base):
    cam=base@T_CAMERA
    return quality_from_geometry((center(ids)-cam[:3,3])@cam[:3,:3],.5,5.,FX,FX,320,240)
def evidence_at(ids,ev,floor):
    p=center(ids)
    x,y=np.rint(p[:,:2]*20).astype('i').T
    z=np.floor((p[:,2]-floor)*4).astype('i')
    ok=(x>=-500)&(x<500)&(y>-500)&(y<=500)&(z>=0)&(z<8)
    out=np.zeros(len(ids),'f')
    out[ok]=ev[z[ok]*1000000+(500+x[ok])*1000+500-y[ok]]
    return out,ok
