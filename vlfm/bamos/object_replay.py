"""Read-only MP4 recorder from existing policy observations; no GT/model calls."""
from pathlib import Path
import cv2
import numpy as np


def frame(policy, rgb, trajectory, step):
    canvas=np.zeros((720,1280,3),np.uint8)
    canvas[:480,:640]=cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),(640,480))
    obstacle=policy._obstacle_map
    occupied=obstacle._map.astype(bool);known=obstacle.explored_area
    gray=np.where(occupied,0,np.where(known,220,65)).astype('uint8')
    image=cv2.cvtColor(np.flipud(gray).copy(),cv2.COLOR_GRAY2BGR)
    if trajectory:
        px=obstacle._xy_to_px(np.asarray(trajectory));px[:,1]=obstacle.size-1-px[:,1]
        cv2.polylines(image,[px.astype('int32')],False,(0,255,0),3)
    backend=getattr(policy,'_object_bayes',None)
    if backend:
        for h in backend.hypotheses:
            px=obstacle._xy_to_px(h.position_mean[None,:2])[0];px[1]=obstacle.size-1-px[1]
            color=(0,255,0) if h.status=='accepted' else (0,0,255) if h.status=='rejected' else (0,255,255)
            cv2.circle(image,tuple(px),8,color,-1)
            cv2.putText(image,str(h.hypothesis_id),tuple(px),cv2.FONT_HERSHEY_SIMPLEX,.6,color,2)
    canvas[:320,640:960]=cv2.resize(image,(320,320))
    value=np.max(policy._value_map._value_map,axis=-1)
    peak=max(float(np.max(value)),1e-8)
    semantic=cv2.applyColorMap(np.flipud(np.clip(value/peak*255,0,255).astype('uint8')).copy(),cv2.COLORMAP_VIRIDIS)
    canvas[:320,960:1280]=cv2.resize(semantic,(320,320))
    lines=[f'Frame {step} | {getattr(policy,"_objectnav_mode","unknown")} | Goal {np.round(policy._last_goal,2)}',
           'Original RGB | Occupancy + trajectory + hypothesis IDs | Original semantic map',
           'Probabilities uncalibrated; instance truth NOT AVAILABLE. Replay at 10 FPS.']
    if backend:
        for h in backend.hypotheses[-12:]:
            event=next((e for e in reversed(backend.events) if e['hypothesis_id']==h.hypothesis_id),{})
            label = 'geometry' if backend.config.geometry_only else f'p={h.existence_probability:.3f}'
            lines.append(f'#{h.hypothesis_id} {h.status} {label} '
                         f'{event.get("observation_type","")} vis={event.get("visibility",0):.2f} '
                         f'PD={event.get("PD",0):.2f} PF={event.get("PF",0):.2f}')
    for i,line in enumerate(lines[:10]):
        cv2.putText(canvas,line,(12,510+i*20),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
    return canvas
