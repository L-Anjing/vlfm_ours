"""Offline verified-detection check for N3-B2 formal runs."""
from concurrent.futures import ProcessPoolExecutor
import json
from navdata_b2 import *
import importlib.util
_spec = importlib.util.spec_from_file_location(
    'nav_n3_b2_replay3', Path(__file__).with_name('replay3.py'))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
replay = _mod.replay
from offline_verify import OfflineRenderer, verify_detection_reports
import time


def check(i):
    g = 'N3_B2'
    d = path(g, i)
    if not (d / 'complete').exists():
        return
    done = d / 'verification.json'
    if not done.exists():
        renderer = OfflineRenderer(cfg)
        try:
            rr = verify_detection_reports(d, fixturedata, renderer)
        finally:
            renderer.close()
        hit = [int(x['frame_id']) for x in rr if x.get('hit')]
        doc = dict(
            task=i, backend=g, detection_frames=len(rr), hit_steps=hit,
            first_verified_step=min(hit, default=None),
            aligned_frames=sum(1 for x in rr if x.get('aligned')),
            unknown_frames=sum(1 for x in rr if x.get('unknown')),
            rows=[dict(frame_id=int(x['frame_id']), aligned=bool(x['aligned']),
                       hit=bool(x.get('hit')), unknown=bool(x.get('unknown')))
                  for x in rr])
        done.write_text(json.dumps(doc))
    replay(g, i)


if __name__ == '__main__':
    while True:
        todo = [i for i in tasks if (path('N3_B2', i) / 'complete').exists()
                and not data('N3_B2', i).exists()]
        if todo:
            with ProcessPoolExecutor(3) as pool:
                list(pool.map(check, todo))
        if all(data('N3_B2', i).exists() for i in tasks):
            break
        time.sleep(10)
