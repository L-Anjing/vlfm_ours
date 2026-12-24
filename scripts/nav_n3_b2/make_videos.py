"""Render N3-B2 single-task films and synchronized N3-B vs N3-B2 comparisons."""
import hashlib
import json
from pathlib import Path
import sys

import cv2
import imageio_ffmpeg as ff
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'nav_n3'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import navdata as nd  # noqa: E402
import navdata_b2 as b2  # noqa: E402

nd.base = b2.B2_BASE
nd.dest = b2.B2_DEST
nd.hist = []
nd.fresh = ['N3_B2']
nd.path = b2.path
nd.data = b2.data

import goal_audit  # noqa: E402,F401
import film  # noqa: E402

film.names['N3_B2'] = 'N3-B2   FIXED DISCRETE + LOCAL HORIZON'
DEST = b2.B2_DEST
BASE = b2.B2_BASE
OLD = ROOT / 'results/nav_backend_n3'
TASKS = [4, 7, 8, 18]
BG = (16, 20, 27)
INK = (242, 246, 248)
DIM = (188, 194, 198)
ACCENT = (247, 212, 15)
cv2.setNumThreads(1)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ascii_text(s):
    return (str(s).replace("…", "..").replace("·", "|").replace("≈", "~")
            .replace("→", "->").replace("²", "^2").replace("—", "-"))


def put(img, text, x, y, scale, color=INK, thick=1, maxw=None):
    text = ascii_text(text)
    if maxw:
        while len(text) > 1 and cv2.getTextSize(text, 0, scale, thick)[0][0] > maxw:
            text = text[:-1]
        if len(text) >= 2 and text != ascii_text(text):
            text = text[:-2] + ".."
    cv2.putText(img, text, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                float(scale), color, int(thick), cv2.LINE_AA)


def make_writer(path, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    w = ff.write_frames(str(path), size, fps=8, pix_fmt_in='bgr24',
                        pix_fmt_out='yuv420p', codec='libx264',
                        macro_block_size=1, quality=None,
                        output_params=['-preset', 'veryfast', '-crf', '22',
                                       '-threads', '2', '-movflags', '+faststart'])
    w.send(None)
    return w


def verify_video(path, frames, size):
    gen = ff.read_frames(str(path), pix_fmt='bgr24',
                         input_params=['-threads', '2'],
                         output_params=['-threads', '1'])
    info = next(gen)
    assert tuple(info['size']) == tuple(size)
    assert info.get('codec') == 'h264' and 'yuv420p' in info.get('pix_fmt', '')
    n = 0
    for _ in gen:
        n += 1
    assert n == frames, (n, frames)
    return dict(width=size[0], height=size[1], frames=n, decoded_frames=n,
                decode_ok=True, video_sha256=sha(path),
                codec=info.get('codec'), pix_fmt=info.get('pix_fmt'))


class RunData:
    def __init__(self, method, task):
        self.method = method
        self.task = int(task)
        if method == 'N3_B2':
            p = b2.path('N3_B2', task)
            video = DEST / 'MP4/N3_B2' / f'N3_B2_task{task:02d}.mp4'
            checked = json.loads((BASE / 'checked' / f'N3_B2_task{task:02d}.json').read_text())
            audit = BASE / 'audit' / f'N3_B2_{task}.json'
        else:
            p = ROOT / 'runtime/nav_n3/runs/N3_full' / f'task_{task:02d}'
            video = OLD / 'MP4/N3_full' / f'N3_full_task{task:02d}.mp4'
            checked = json.loads((ROOT / 'runtime/nav_n3/checked' /
                                  f'N3_full_task{task:02d}.json').read_text())
            audit = ROOT / 'runtime/nav_n3/audit' / f'N3_full_{task}.json'
        self.ep = json.loads((p / 'episode.json').read_text())
        self.rows = [json.loads(x) for x in (p / 'telemetry.jsonl').open()]
        self.video = video
        self.checked = checked
        self.audit = json.loads(audit.read_text()) if audit.exists() else {}
        self.n = len(self.rows)
        self.actions_sha = self.ep['actions_sha256']
        assert checked['actions'] == self.actions_sha
        assert checked['frames'] == self.n
        self.cum_coll = np.cumsum([int(bool(r.get('collision'))) for r in self.rows]).tolist()


def row_info(d, t):
    r = d.rows[min(max(t, 0), d.n - 1)]
    z = r.get('nav') or {}
    f = z.get('raw_goal_xy')
    app = z.get('approach_xy')
    return dict(
        mode=r.get('mode', ''), action=int(r.get('action', -1)),
        action_name=r.get('action_name') or {0: 'STOP', 1: 'MOVE_FORWARD',
                                             2: 'TURN_LEFT', 3: 'TURN_RIGHT'}.get(r.get('action'), '?'),
        status=z.get('status', ''), raw_goal=f, approach=app,
        replan=z.get('replan_reason') or '',
        plans=z.get('plan_count', 0), replans=z.get('replan_count', 0),
        collisions=d.cum_coll[min(max(t, 0), d.n - 1)],
        motion_blocked=bool(z.get('motion_blocked')),
        local_horizon=bool(z.get('local_horizon')),
        stop_kind=z.get('stop_kind') or '',
        local_goal=z.get('local_horizon_goal_xy'),
        target_abandoned=bool(z.get('target_abandoned')),
        queue=''.join('SFLR'[a] if a < 4 else '?' for a in (z.get('sequence') or [])[:5]) or '-',
        remaining=z.get('remaining_actions'),
    )


def panel(frame, title, lines, ended=False):
    img = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
    cv2.rectangle(img, (0, 0), (960, 30), BG, -1)
    put(img, title, 8, 21, .58, INK, 1, 944)
    cv2.rectangle(img, (0, 540 - 42), (960, 540), BG, -1)
    for j, line in enumerate(lines):
        put(img, line, 8, 540 - 42 + 18 + j * 19, .44,
            ACCENT if ended else INK, 1, 944)
    if ended:
        msg = 'ENDED: last frame retained'
        (tw, _), _ = cv2.getTextSize(msg, 0, .72, 2)
        x0 = max(0, (960 - tw) // 2 - 10)
        cv2.rectangle(img, (x0, 248), (min(960, x0 + tw + 20), 286), (0, 0, 0), -1)
        put(img, msg, x0 + 10, 274, .72, ACCENT, 2)
    return img


def card(lines):
    img = np.full((540, 960, 3), (18, 24, 33), np.uint8)
    cv2.rectangle(img, (0, 0), (960, 6), (45, 120, 190), -1)
    for j, line in enumerate(lines):
        put(img, line, 22, 40 + j * 35, .64,
            ACCENT if any(k in line for k in ('STOP', 'FAIL', 'ABANDON', 'ENDED')) else INK,
            1, 916)
    return img


def detail_lines(d, t, ended):
    z = row_info(d, t)
    def fmt(p):
        return '-' if p is None else f'({p[0]:.2f},{p[1]:.2f})'
    lines = [
        f"STEP {min(t, d.n - 1):03d}/{d.n - 1:03d}  MODE {z['mode'].upper()}  ACTION {z['action_name']}",
        f"status: {z['status'] or '-'}  stop_kind: {z['stop_kind'] or '-'}",
        (f"raw_goal: {fmt(z['raw_goal'])}  local: {fmt(z['local_goal'])}  approach: {fmt(z['approach'])}"
         if z.get('local_goal') is not None else
         f"raw_goal: {fmt(z['raw_goal'])}  approach: {fmt(z['approach'])}"),
        f"plan_count: {z['plans']}  replan_count: {z['replans']}  replan_reason: {z['replan'] or '-'}",
        f"cumulative_collisions: {z['collisions']}  motion_blocked: {z['motion_blocked']}  local_horizon: {z['local_horizon']}",
        f"queue: {z['queue']}  remaining: {z['remaining']}",
        f"success={int(d.ep['success'])}  spl={d.ep['spl']:.3f}  steps={d.ep['steps']}  collisions={d.ep['collision_count']}",
        f"episode actions sha256: {d.actions_sha[:32]}...",
    ]
    if ended:
        lines.insert(0, f"ENDED @ step {d.n - 1} (last frame retained)")
    return lines


def read_frames(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f'cannot open {path}')
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def compose(task):
    old = RunData('N3_full', task)
    new = RunData('N3_B2', task)
    out = DEST / 'MP4/comparisons' / f'task_{task:02d}_compare_N3B_N3B2.mp4'
    out.parent.mkdir(parents=True, exist_ok=True)
    of = read_frames(old.video)
    nf = read_frames(new.video)
    assert len(of) == old.n and len(nf) == new.n
    n_frames = max(old.n, new.n)
    writer = make_writer(out, (1920, 1080))
    for t in range(n_frames):
        oe, ne = t >= old.n, t >= new.n
        ofr = of[min(t, old.n - 1)]
        nfr = nf[min(t, new.n - 1)]
        o_lines = [
            f"t={min(t, old.n - 1):03d} | " + ' | '.join(
                (row_info(old, t)['mode'], row_info(old, t)['action_name'],
                 row_info(old, t)['status'])),
            f"raw {row_info(old, t)['raw_goal']}  approach {row_info(old, t)['approach']}  "
            f"replans {row_info(old, t)['replans']}  coll {row_info(old, t)['collisions']}",
        ]
        n_lines = [
            f"t={min(t, new.n - 1):03d} | " + ' | '.join(
                (row_info(new, t)['mode'], row_info(new, t)['action_name'],
                 row_info(new, t)['status'])),
            f"raw {row_info(new, t)['raw_goal']}  approach {row_info(new, t)['approach']}  "
            f"replans {row_info(new, t)['replans']}  coll {row_info(new, t)['collisions']}",
        ]
        canvas = np.full((1080, 1920, 3), (12, 16, 22), np.uint8)
        canvas[0:540, 0:960] = panel(
            ofr, f"N3-B (frozen) | task {task:02d} | actions sha {old.actions_sha[:10]}",
            o_lines, oe)
        canvas[0:540, 960:1920] = panel(
            nfr, f"N3-B2 (fixed) | task {task:02d} | actions sha {new.actions_sha[:10]}",
            n_lines, ne)
        canvas[540:1080, 0:960] = card(detail_lines(old, t, oe))
        canvas[540:1080, 960:1920] = card(detail_lines(new, t, ne))
        canvas[538:542, :] = (230, 230, 230)
        canvas[:, 958:962] = (230, 230, 230)
        writer.send(canvas)
    writer.close()
    ver = verify_video(out, n_frames, (1920, 1080))
    meta = dict(task=task, video=str(out.relative_to(ROOT)), kind='comparison',
                methods=['N3_full', 'N3_B2'], frames=n_frames,
                source_frames={'N3_full': old.n, 'N3_B2': new.n},
                actions_sha256={'N3_full': old.actions_sha, 'N3_B2': new.actions_sha},
                sources={'N3_full': str(old.video.relative_to(ROOT)),
                         'N3_B2': str(new.video.relative_to(ROOT))},
                verification=ver)
    (BASE / 'video_meta').mkdir(parents=True, exist_ok=True)
    (BASE / 'video_meta' / (out.stem + '.json')).write_text(json.dumps(meta, indent=2))
    print('COMPOSED', out, n_frames, flush=True)
    return meta


def main():
    # Show the explicit planner status (e.g. explore_local_horizon) on frames
    # where Local Horizon staging intentionally has no raw frontier goal.
    original_stage = film.stage

    def stage(r, d, s, t):
        if d is None and r.get('mode') == 'explore':
            st = (r.get('nav') or {}).get('status')
            if st:
                return str(st).upper()
        return original_stage(r, d, s, t)

    film.stage = stage
    # B2 single-task rich films for the four requested comparison tasks.
    for i in TASKS:
        film.film('N3_B2', i)
    metas = [compose(i) for i in TASKS]
    # Video index for B2 deliverables.
    rows = []
    for i in TASKS:
        v = DEST / 'MP4/N3_B2' / f'N3_B2_task{i:02d}.mp4'
        ck = json.loads((BASE / 'checked' / f'N3_B2_task{i:02d}.json').read_text())
        ep = json.loads((b2.path('N3_B2', i) / 'episode.json').read_text())
        assert ck['actions'] == ep['actions_sha256']
        rows.append(dict(category='single', task=i, methods='N3_B2',
                         video=str(v.relative_to(ROOT)), frames=int(ck['frames']),
                         fps=8, width=1600, height=900, decode_ok=True,
                         decoded_frames=int(ck['frames']),
                         video_sha256=sha(v), actions_sha256=ck['actions'],
                         success=float(ep['success']), spl=float(ep['spl']),
                         steps=int(ep['steps'])))
    for m in metas:
        rows.append(dict(category='comparison', task=m['task'],
                         methods='N3_full+N3_B2', video=m['video'],
                         frames=m['frames'], fps=8, width=1920, height=1080,
                         decode_ok=m['verification']['decode_ok'],
                         decoded_frames=m['verification']['decoded_frames'],
                         video_sha256=m['verification']['video_sha256'],
                         actions_sha256=json.dumps(m['actions_sha256'], sort_keys=True),
                         success='', spl='', steps=''))
    import pandas as pd
    pd.DataFrame(rows).to_csv(DEST / 'video_index.csv', index=False)
    print('WROTE video_index', len(rows))


if __name__ == '__main__':
    main()
