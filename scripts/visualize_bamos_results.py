#!/usr/bin/env python3
"""Standalone scientific panels from saved actual observations/rankings (no GT)."""
import argparse
import json
from pathlib import Path
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    run = Path(args.run)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rankings = [json.loads(l) for l in (run / 'rankings.jsonl').open()] if (run / 'rankings.jsonl').exists() else []
    snapshots = sorted((run / 'maps').glob('*.npz'))
    if snapshots:
        # Max actual visible support is chosen purely for legibility, no GT or success selection.
        name = max(snapshots, key=lambda f: int(np.load(f)['actual_visibility'].sum()))
        with np.load(name) as a:
            fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
            axes = axes.ravel()
            axes[0].imshow(a['rgb'])
            axes[0].set_title(f'Actual RGB / frame {int(a["frame_id"])}')
            n = a['occupancy'].shape[0]
            ppm = float(a['pixels_per_meter'])
            extent = [n / (2 * ppm), -n / (2 * ppm), n / (2 * ppm), -n / (2 * ppm)]
            # Image row is +x, column is -y. Use physical horizontal -y, vertical x.
            occupancy = np.where(a['explored'], 0.75, 0.3)
            occupancy[a['occupancy']] = 0
            axes[1].imshow(occupancy, cmap='gray', vmin=0, vmax=1, extent=extent)
            axes[1].set_title('VLFM occupancy / unknown gray')
            if 'original_value' in a:
                value = np.max(a['original_value'], axis=2) if a['original_value'].ndim == 3 else a['original_value']
                axes[2].imshow(value, extent=extent, cmap='viridis')
                axes[2].set_title('Original VLFM Value Map')
            else:
                axes[2].text(.1, .5, 'Value map unavailable in this snapshot')
            xy = a['xy']
            side = int(np.sqrt(len(xy)))
            grid = a['probability'][:-1].reshape(side, side)
            r = float(a['resolution'])
            xmin = xy[:, 0].min() - r / 2
            xmax = xy[:, 0].max() + r / 2
            ymin = xy[:, 1].min() - r / 2
            ymax = xy[:, 1].max() + r / 2
            image_extent = [ymax, ymin, xmax, xmin]
            im = axes[3].imshow(grid[:, ::-1], extent=image_extent, cmap='magma')
            fig.colorbar(im, ax=axes[3], label='cell probability')
            axes[3].set_title(f'Target belief / exterior mass={a["probability"][-1]:.3f}')
            axes[4].imshow(a['actual_visibility'].reshape(side, side)[:, ::-1],
                           extent=image_extent,
                           cmap='Blues',
                           vmin=0,
                           vmax=1)
            axes[4].set_title('Actual RGB-D visibility (0.8m plane)')
            trajectory = a['trajectory']
            pose = a['pose']
            for ax in (axes[1], axes[2], axes[3], axes[4]):
                ax.plot(trajectory[:, 1], trajectory[:, 0], color='lime', lw=1)
                ax.plot(pose[1, 3], pose[0, 3], 'o', color='cyan', markersize=5)
                ax.set_xlabel('episodic y (m; reversed)')
                ax.set_ylabel('episodic x (m)')
                ax.set_xlim(pose[1, 3] + 8, pose[1, 3] - 8)
                ax.set_ylim(pose[0, 3] + 8, pose[0, 3] - 8)
            observations = [json.loads(l) for l in (run / 'observations.jsonl').open()]
            events = [o for o in observations if o['episode_id'] == str(a['episode_id'])]
            for status, color in [('VALID_DETECTION', 'green'), ('VALID_NO_DETECTION', 'gray'),
                                  ('INVALID_OBSERVATION', 'red')]:
                frames = [e['frame_id'] for e in events if e['status'] == status]
                axes[5].scatter(frames, [status] * len(frames), s=5, color=color)
            axes[5].axvline(int(a['frame_id']),color='blue',linestyle='--',label='snapshot frame')
            axes[5].legend(fontsize=8)
            axes[5].set_title('Detection events / actual episode')
            axes[5].set_xlabel('frame / step (zero based)')
            fig.savefig(out / 'belief_visibility.png', dpi=170)
            plt.close(fig)
    changed = [r for r in rankings if r['original_top_frontier'] != r['joint_top_frontier']]
    chosen = max(changed or rankings, key=lambda r: len(r['candidates']), default=None)
    if chosen and chosen['candidates']:
        rows = chosen['candidates']
        x = np.arange(len(rows))
        fig, axes = plt.subplots(1, 2, figsize=(13, 4), constrained_layout=True)
        for key in ('semantic_score_normalized', 'information_gain_normalized', 'joint_score'):
            axes[0].plot(x, [r[key] for r in rows], '-o', label=key)
        axes[0].set(xlabel='candidate in original rank order', ylabel='normalized score')
        axes[0].legend(fontsize=8)
        axes[1].bar(x, [r['information_gain'] for r in rows])
        axes[1].set(xlabel='candidate', ylabel='IG (nats)', title=f'Frame {chosen["frame_id"]} / {chosen["mode"]}')
        fig.savefig(out / 'frontier_scores.png', dpi=170)
        plt.close(fig)
        (out / 'frontier_example.json').write_text(json.dumps(chosen, indent=2))
    print('saved', out)


if __name__ == '__main__': main()
