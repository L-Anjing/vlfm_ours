#!/usr/bin/env python3
"""Evaluate predicted approach poses against later actual observations; no GT."""
import argparse
import json
from pathlib import Path
import math
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    args = parser.parse_args()
    run = Path(args.run)
    observations = [json.loads(l) for l in (run / 'observations.jsonl').open()]
    rankings = [json.loads(l) for l in (run / 'rankings.jsonl').open()]
    by_episode = {}
    for obs in observations:
        by_episode.setdefault(obs['episode_id'], []).append(obs)
    outcomes = []
    for rank in rankings:
        match = next((c for c in rank['candidates'] if np.allclose(c['frontier_xy'], rank['actual_selected_frontier'])),
                     None)
        if match is None or match['predicted_view_xy'] is None: continue
        later = [
            o for o in by_episode.get(rank['episode_id'], [])
            if rank['frame_id'] < o['frame_id'] <= rank['frame_id'] + 40
        ]
        close = [
            o for o in later if np.linalg.norm(np.array(o['camera_pose'])[:2, 3] - match['predicted_view_xy']) <= .5
        ]
        actual = close[0] if close else None
        angle = None
        if actual is not None:
            pose = np.array(actual['camera_pose'])
            yaw = math.atan2(pose[1, 0], pose[0, 0])
            d = yaw - match['predicted_yaw']
            angle = abs(math.atan2(math.sin(d), math.cos(d)))
        outcomes.append({
            'episode_id': rank['episode_id'],
            'frame_id': rank['frame_id'],
            'predicted_xy': match['predicted_view_xy'],
            'predicted_yaw': match['predicted_yaw'],
            'observed_nearby_frame': actual['frame_id'] if actual else None,
            'yaw_error_degrees': math.degrees(angle) if angle is not None else None
        })
    errors = [o['yaw_error_degrees'] for o in outcomes if o['yaw_error_degrees'] is not None]
    result = {
        'prediction_is_not_a_command': True,
        'max_future_frames': 40,
        'position_tolerance_m': .5,
        'selected_frontiers_with_reachable_prediction': len(outcomes),
        'later_nearby_observations': len(errors),
        'within_15_degrees': sum(e <= 15 for e in errors),
        'mean_yaw_error_degrees': float(np.mean(errors)) if errors else None,
        'outcomes': outcomes
    }
    (run / 'view_execution_diagnostics.json').write_text(json.dumps(result, indent=2))
    print({k: v for k, v in result.items() if k != 'outcomes'})


if __name__ == '__main__': main()
