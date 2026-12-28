"""Independent, read-only entrance proposals from observed obstacles on the 20 cm raster."""
import cv2
from scipy.ndimage import label
import numpy as np

OFFSET=np.array([-24.925,-24.875])
SCALE=np.array([.2,.2])


def centers(cells):
    return np.asarray(cells)*SCALE+OFFSET


def cells(points):
    return np.rint((np.asarray(points)-OFFSET)/SCALE).astype(int)


def openings(occ,robot):
    # Find close-facing occupied ends across a clear centre, independent of region IDs.
    rx,ry=cells(robot)
    ox,oy=max(0,rx-27),max(0,ry-27)
    grid=occ[oy:ry+28,ox:rx+28]
    if not grid.size:return []
    wall=(grid==100).astype(np.uint8)
    thick=(cv2.boxFilter(wall,cv2.CV_16U,(3,3),normalize=False)>=3)&(wall!=0)
    free=(grid==0).astype(np.uint8)
    clearance=cv2.distanceTransform(1-wall,cv2.DIST_L2,5)
    safe=(free.astype(bool)&(clearance>=1.8)).astype(np.uint8)
    cc,_=label(safe)
    y,x=np.where(safe)
    if not len(y):return []
    dist=np.hypot(x+ox-rx,y+oy-ry)
    if dist.min()>2.5:return []
    k=dist.argmin()
    use=(cc[y,x]==cc[y[k],x[k]])&(dist<=18)&(clearance[y,x]<=5)
    x,y=x[use],y[use]
    props=[]
    h,w=grid.shape
    for dx,dy in [(1,0),(0,1),(1,1),(1,-1)]:
        radius=int(9/np.hypot(dx,dy))
        def at(array,k):
            return array[(y[:,None]+k*dy).clip(0,h-1),(x[:,None]+k*dx).clip(0,w-1)]
        span=np.arange(1,radius+1)
        sides=[at(thick,span*j) for j in (-1,1)]
        left,right=[m.argmax(1)+1 for m in sides]
        keep=sides[0].any(1)&sides[1].any(1)&(abs(left-right)<=1)&(left+right<=radius)
        for idx in np.flatnonzero(keep):
            xx,yy=x[idx],y[idx]
            line=np.arange(1-left[idx],right[idx])
            if np.any(grid[yy+line*dy,xx+line*dx]==100):continue
            v=np.array([-dy,dx])/np.hypot(dx,dy)
            probe=np.rint(np.arange(-5,6)[:,None]*v+[xx,yy]).astype(int)
            if np.any(probe<0) or np.any(probe>=[w,h]):continue
            vals=grid[probe[:,1],probe[:,0]]
            if (vals[2:9]==100).any():continue
            # Distinguish bottlenecks from a long constant-width corridor.
            depths=clearance[probe[:,1],probe[:,0]]
            if max(depths[0],depths[-1])<clearance[yy,xx]+.65 and not np.any(vals==-1):continue
            center=centers([xx+ox,yy+oy])
            normal=v.copy()
            if (center-robot)@normal<0:normal=-normal
            props.append(((left[idx]+right[idx])*np.hypot(dx,dy)*.2,center,normal))
    selected=[]
    for width,p,v in sorted(props,key=lambda item:item[0]):
        if not any(np.linalg.norm(p-q)<.8 for q,_,_ in selected):selected.append((p,v,width))
    return selected


def coarse(mask, occupied):
    # RGB-D grid rows = +x, columns = -y. Shadow grid columns = +x, rows = +y.
    # Each block midpoint lies at fine index 4*k + 1.5.
    def reduce(x, op):
        return op(x.reshape(250,4,250,4),axis=(1,3)).T[::-1]
    return np.where(reduce(occupied,np.any),100,np.where(reduce(mask,np.all),0,-1)).astype('int8')


