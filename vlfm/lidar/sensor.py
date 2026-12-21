"""MID-360-like simulated LiDAR, sampled from five concurrent axial depth views."""
from dataclasses import dataclass
import numpy as np

FX=320/np.tan(np.deg2rad(39.5))
VFOV=np.rad2deg(2*np.arctan(240/FX))
# Right-handed forward/left/up -> Habitat right/up/back
H=np.array([[0.,-1,0],[0,0,1],[-1,0,0]])

@dataclass(frozen=True)
class Config:
    name:str='mid360_like'
    vertical:tuple=(-7.,52.)
    horizontal:float=360.
    min_range:float=.1
    physical_max:float=40.
    mapping_max:float=20.
    rate:int=200000
    frequency:int=10
    translation:tuple=(.06,0.,.65)
    pitch:float=0.
    resolution:int=384
    face_fov:float=92.
    seed:int=100
    noise:float=0.
    dropout:float=0.
    @property
    def count(self):return self.rate//self.frequency

def tf(x=0.,y=0.,z=0.,yaw=0.,pitch=0.):
    c,s=np.cos(yaw),np.sin(yaw)
    a,b=np.cos(pitch),np.sin(pitch)
    return np.array([[c*a,-s,-c*b,x],[s*a,c,-s*b,y],[b,0,a,z],[0,0,0,1.]])

def transform(T,p):
    return p@T[:3,:3].T+T[:3,3]

def habitat_base(position,rotation):
    import quaternion
    T=np.eye(4)
    T[:3,:3]=quaternion.as_rotation_matrix(rotation)@H
    T[:3,3]=position
    return T

T_CAMERA=tf(z=.88)

class Sensor:
    def __init__(self,c=Config()):
        self.c=c
        self.extrinsic=tf(*c.translation,pitch=np.deg2rad(c.pitch))
        # Optical axes of 4 side faces plus zenith. Slight overlap is only for QA.
        self.rot=np.array([tf(yaw=i*np.pi/2)[:3,:3] for i in range(4)]+[tf(pitch=np.pi/2)[:3,:3]])
        self.f=c.resolution/2/np.tan(np.deg2rad(c.face_fov/2))
        self.center=(c.resolution-1)/2
        self.table={}
    def specs(self):
        import habitat_sim as h
        out=[]
        for i in range(5):
            s=h.CameraSensorSpec()
            s.uuid='mid_'+str(i);s.sensor_type=h.SensorType.DEPTH
            s.resolution=[self.c.resolution]*2
            s.hfov=self.c.face_fov;s.near=.02;s.far=self.c.physical_max+2
            s.position=(H@self.c.translation).tolist()
            s.orientation=[np.pi/2 if i==4 else 0,i*np.pi/2 if i<4 else 0,0]
            out.append(s)
        return out
    def pattern(self,frame):
        # Stratified azimuth, irrational elevation sweep, separate cyclic scan phases.
        phase=frame%32
        if phase in self.table:return self.table[phase]
        i=np.arange(self.c.count)
        az=np.deg2rad(self.c.horizontal)*(i+.5)/len(i)-np.pi
        lo,hi=np.deg2rad(self.c.vertical)
        el=lo+(hi-lo)*((i*.618033988749895+phase*.41421356)%1)
        d=np.stack([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)],1)
        d=d@self.extrinsic[:3,:3].T
        face=np.argmax(d@self.rot[:,:,0].T,axis=1)
        local=np.einsum('ij,ijk->ik',d,self.rot[face])
        assert np.all(local[:,0]>0)
        u,v=np.rint(self.center-self.f*local[:,1:]/local[:,:1]).astype(int).T
        assert min(u.min(),v.min())>=0 and max(u.max(),v.max())<self.c.resolution
        # Use actual rendered pixel direction. Never interpolate across a depth discontinuity.
        ray=np.stack([np.ones(len(u)),(self.center-u)/self.f,(self.center-v)/self.f],1)
        ray=np.einsum('ijk,ik->ij',self.rot[face],ray)
        _,idx=np.unique((face*self.c.resolution+v)*self.c.resolution+u,return_index=True)
        radial=np.linalg.norm(ray,axis=1)
        direction=ray/radial[:,None]
        elev=np.arcsin((direction@self.extrinsic[:3,:3])[:,2])
        idx=idx[(elev[idx]>=lo)&(elev[idx]<=hi)]
        self.table[phase]=(face[idx],v[idx],u[idx],direction[idx],radial[idx])
        return self.table[phase]
    def measure(self,depths,frame):
        face,v,u,_,radial=self.pattern(frame)
        r=depths[face,v,u]*radial
        if self.c.noise or self.c.dropout:
            rng=np.random.default_rng([self.c.seed,frame])
            r+=rng.normal(0,self.c.noise,len(r))
            r[rng.random(len(r))<self.c.dropout]=np.nan
        valid=np.isfinite(r)&(r>=self.c.min_range)&(r<=self.c.physical_max)
        return np.where(valid,r,np.nan).astype('f')
    def points(self,r,frame,coordinate='base',base=None):
        ok=np.isfinite(r)&(r>=self.c.min_range)&(r<=self.c.physical_max)
        offset=self.pattern(frame)[3][ok]*r[ok,None]
        if coordinate=='lidar':return offset@self.extrinsic[:3,:3]
        pts=offset+self.extrinsic[:3,3]
        if coordinate=='base':return pts
        if coordinate not in ('world','episodic') or base is None:raise ValueError(coordinate)
        return transform(base,pts)
    def rays(self,r,frame,base):
        ok=np.isfinite(r)&(r>=self.c.min_range)&(r<=self.c.physical_max)
        origin=(base@self.extrinsic)[:3,3]
        d=self.pattern(frame)[3][ok]@base[:3,:3].T
        return origin,origin+d*np.minimum(r[ok,None],self.c.mapping_max),r[ok]<=self.c.mapping_max

def camera_directions(stride=8):
    v,u=np.mgrid[stride//2:480:stride,stride//2:640:stride]
    return np.stack([np.ones_like(u),(319.5-u)/FX,(239.5-v)/FX],-1).reshape(-1,3)

def camera_cloud(depth,base,stride=8):
    d=depth.ravel()
    dirs=camera_directions(stride)
    ok=np.isfinite(d)&(d>.5)&(d<5)
    cam=base@T_CAMERA
    return cam[:3,3],transform(cam,dirs[ok]*d[ok,None]),ok
