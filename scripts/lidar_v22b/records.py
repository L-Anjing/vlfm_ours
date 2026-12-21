"""Compact, synchronous video inputs. No simulator state reconstruction required."""
import cv2,zlib,struct
import numpy as np
from vlfm.lidar_b.lookahead import direction,tf,projected
def record(hook,p):
    raw=p._observations_cache['object_map_rgbd'][0][0]
    rgb=cv2.imencode('.jpg',raw[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,89])[1].tobytes()
    def raster(grid):return grid.state.reshape(2048,2048)[524:1524:2,524:1524:2]
    mapdata=raster(hook.laser).copy()
    mapdata[raster(hook.cam)>0]|=4
    def mark(ids,bit):
        ix,ok=projected(ids)
        ix=ix[ok]
        mapdata[(ix//1000)//2,(ix%1000)//2]|=bit
    q=None
    if 'goal' in hook.row:
        r=direction(hook.cam,hook.row['goal'],p._observations_cache['robot_xy'])
        if r is not None:
            site,d,_=r
            q=tf(*site,yaw=np.arctan2(d[1],d[0]))
            ids=hook.laser.cast(q,2).bev
            mark(ids,8)
            mark(ids[(hook.cam.state[ids]==0)&(hook.laser.state[ids]==1)],16)
    mark(hook.current,32)
    heat=np.clip(p._value_map._value_map[::2,::2,0]*650,0,255).astype('B')
    ev=(hook.ctrl.surface.map_2d()[::2,::2]*255).astype('B')
    encoded=zlib.compress(np.stack([heat,mapdata,ev]).tobytes(),1)
    with (hook.out/'frames.bin').open('ab') as f:
        f.write(struct.pack('<4I',hook.row['t'],hook.row['action'],len(rgb),len(encoded))+rgb+encoded)
