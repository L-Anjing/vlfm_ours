"""Evaluation-only sufficient records for later semantic instance verification.

No GT is read here. Original SAM/cloud return values are passed through intact.
"""
import json
from pathlib import Path
import numpy as np
from .object_association import sample, match_cloud


class DetectionEvaluationCapture:
    def __init__(self, output):
        self.output=Path(output)
        self.key=None
        self.reports=[]

    def begin(self, episode, frame, rgbd, category):
        key=(episode,frame)
        if key==self.key:return
        self.key=key;self.reports=[]
        rgb,depth,pose,near,far,fx,fy=rgbd
        self.info=dict(episode_id=episode,frame_id=frame,camera_pose=pose.tolist(),
                      fx=float(fx),fy=float(fy),width=depth.shape[1],height=depth.shape[0],
                      min_depth=near,max_depth=far,category=category)

    def mask(self, image, box, mask):
        y,x=np.where(mask>0)
        ids=np.linspace(0,len(x)-1,min(96,len(x))).astype(int) if len(x) else np.array([],int)
        self.reports.append(dict(box=list(box),mask_pixels=np.c_[x[ids],y[ids]].tolist(),
                                 rgb_samples=image[y[ids],x[ids]].tolist(),_cloud=None))

    def cloud(self, value):
        if self.reports:self.reports[-1]['_cloud']=value

    def finish(self, policy, actual_goal, latency):
        backend=getattr(policy,'_object_bayes',None)
        xyz=None
        if actual_goal is not None:
            if backend is not None and backend.config.mode=='bayes_active':
                h=next((h for h in backend.hypotheses if h.hypothesis_id==backend.selected_id),None)
                cloud=h.point_cloud if h is not None else np.empty((0,4))
            else:
                cloud=policy._object_map.get_target_cloud(policy._target_object) if policy._object_map.has_object(policy._target_object) else np.empty((0,4))
            if len(cloud):
                d=np.linalg.norm(cloud[:,:2]-actual_goal,axis=1);i=int(d.argmin())
                if d[i]<1e-3:xyz=cloud[i,:3].tolist()
        mode=getattr(policy,'_objectnav_mode','unknown')
        nav=dict(episode_id=self.key[0],frame_id=self.key[1],mode=mode,
                 actual_goal=None if actual_goal is None else actual_goal.tolist(),goal_xyz=xyz,
                 hypothesis_id=backend.selected_id if backend is not None and backend.config.mode=='bayes_active' else None,
                 full_policy_latency_s=latency)
        with (self.output/'navigation_eval.jsonl').open('a') as f:f.write(json.dumps(nav)+'\n')
        v2=getattr(policy,'_search_v2',None)
        frame_records={}
        if v2 is not None and getattr(v2,'frame_records',None):
            frame_records={int(r['detection_index']):r for r in v2.frame_records}
        rows=[]
        for idx,report in enumerate(self.reports):
            r=dict(report)
            cloud=r.pop('_cloud')
            r['hypothesis_id']=None;r['cloud_samples']=[]
            if cloud is not None and len(cloud):
                points=sample(cloud,192)
                if xyz is not None:
                    d=np.linalg.norm(cloud[:,:3]-xyz,axis=1);i=int(d.argmin())
                    if d[i]<1e-3:points=np.r_[points,cloud[i:i+1,:3]]
                r['cloud_samples']=points.tolist()
                if backend is not None:
                    h,reason,_=match_cloud(cloud,backend.hypotheses,policy._target_object,backend.config)
                    if h is not None and reason=='matched':r['hypothesis_id']=h.hypothesis_id
            if v2 is not None:
                fr=frame_records.get(idx,{})
                r['instance_id']=fr.get('instance_id')
                r['instance_association']=fr.get('association')
                r['report_id']=fr.get('report_id')
                r['instance_status']=fr.get('status')
                r['detection_index']=idx
            rows.append(r)
        if rows:
            with (self.output/'detection_reports_eval.jsonl').open('a') as f:
                f.write(json.dumps({**self.info,'detections':rows})+'\n')
