"""Re-record the first two fixed normal trials, checking every action before publication."""
import json
import os
from pathlib import Path
import subprocess
import cv2

root=Path(__file__).resolve().parents[1]
base=root/'results/bayesian_object_map'
run=base/'normal/object_v2_active'
out=base/'replay_check'
if out.exists() or not (run/'COMPLETED.json').is_file():raise SystemExit('Require completed run and fresh recording folder')
fixture=base/'source_analysis/expanded_fixture/hm3d_24.json.gz'
env={**os.environ,'OBJECT_ERROR_CONDITION':'normal','BAMOS_SEED':'100','BAMOS_MISS_RATE':'0.0',
     'OBJECT_VIDEO_EPISODES':'0,1','BAMOS_OUTPUT':str(out)}
with (base/'replay_check.log').open('x') as f:
    subprocess.run([root/'scripts/run_object_bayes_active.sh',f'habitat.dataset.data_path={fixture}',
                    'habitat_baselines.test_episode_count=2'],env=env,cwd=root,stdout=f,stderr=subprocess.STDOUT,check=True)
def episodes(d):return list(map(json.loads,(d/'episodes.jsonl').open()))
actual=episodes(out)
if len(actual)!=2:raise ValueError('Incomplete recording')
validated=[]
for old,new in zip(episodes(run),actual):
    for k in ('scene_id','episode_id','target_category','seed','actions','success','spl','episode_steps'):
        if old[k]!=new[k]:raise ValueError(f"Recording differs at {k} in episode {old['episode_id']}")
    path=out/'video'/f"episode_{old['episode_id']}.mp4"
    video=cv2.VideoCapture(str(path))
    n=0
    while video.read()[0]:n+=1
    video.release()
    if n!=old['episode_steps']:raise ValueError('Video frame count differs')
    dest=root/'results/MP4'/('v2_normal_'+path.stem+('_success.mp4' if old['success'] else '_failure.mp4'))
    if dest.exists():raise FileExistsError(dest)
    validated.append((path,dest))
for path,dest in validated:path.rename(dest)
print('Verified and published',len(validated),'replays')
