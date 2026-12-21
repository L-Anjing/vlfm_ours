"""Compose synchronized multi-method comparison and frontier-diagnostic MP4s.

All inputs are the checked, formal closed-loop panel videos (8 fps, one frame per
Habitat action).  Derived videos preserve the action clock: shorter methods keep
their last frame and are marked ended; no playback speed is changed.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg as ff
cv2.setNumThreads(1)
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "results/nav_backend_n3"
MP4 = DEST / "MP4"
RUNTIME = ROOT / "runtime/nav_n3"
CHECKED = RUNTIME / "checked"
META = RUNTIME / "products_meta"
CHECKED_OUT = RUNTIME / "checked_products"
FPS = 8
BG = (16, 20, 27)
INK = (242, 246, 248)
DIM = (188, 194, 198)
ACCENT = (247, 212, 15)
SHORT = {
    "N0": "N0 PointNav", "N1": "N1 A* Lookahead", "N2": "N2 SCAN RGB-D",
    "N2L": "N2-L SCAN LiDAR", "N3_A": "N3-A Discrete + legacy goal",
    "N3_full": "N3-B Discrete + Explore resolver", "N3_C": "N3-C Discrete + dual resolver",
    "N3_raw": "N3-Raw direct discrete", "N1c": "N1c A* rerun",
    "N2c": "N2c SCAN RGB-D rerun", "N2Lc": "N2Lc SCAN LiDAR rerun",
}
HIST = {"N0", "N1", "N2", "N2L"}
ACTION = {0: "STOP", 1: "FWD", 2: "TURN_LEFT", 3: "TURN_RIGHT"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run_dir(g, i):
    base = (ROOT / "runtime/nav_backend/runs") if g in HIST else (RUNTIME / "runs")
    return base / g / f"task_{i:02d}"


def source_video(g, i):
    return MP4 / g / f"{g}_task{i:02d}.mp4"


def ascii_text(s):
    return (str(s).replace("…", "..").replace("·", "|").replace("≈", "~")
            .replace("→", "->").replace("²", "^2").replace("—", "-")
            .replace("–", "-"))


def clipped(text, scale, thick, maxw):
    text = ascii_text(text)
    if not maxw or cv2.getTextSize(text, 0, scale, thick)[0][0] <= maxw:
        return text
    if cv2.getTextSize("..", 0, scale, thick)[0][0] > maxw:
        return ""
    cut = text
    while len(cut) > 0 and cv2.getTextSize(cut + "..", 0, scale, thick)[0][0] > maxw:
        cut = cut[:-1]
    return cut + ".."


def put(img, text, x, y, scale, color=INK, thick=1, maxw=None):
    text = clipped(text, scale, thick, maxw) if maxw else ascii_text(text)
    cv2.putText(img, text, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                float(scale), color, int(thick), cv2.LINE_AA)
    return text


def fit_text(text, scale, thick, maxw):
    return clipped(text, scale, thick, maxw)


def short(x, n=5):
    return "-" if x is None else f"{x:.{n}f}"


class MethodData:
    """Per-frame telemetry + offline goal-validity audit for one formal run."""

    def __init__(self, g, i):
        self.g = g
        self.i = i
        p = run_dir(g, i)
        self.ep = json.loads((p / "episode.json").read_text())
        self.telemetry = [json.loads(x) for x in (p / "telemetry.jsonl").open()]
        audit = json.loads((RUNTIME / "audit" / f"{g}_{i}.json").read_text())
        self.details = audit["details"]
        self.segments = {s["segment_id"]: s for s in audit["segments"]}
        self.actions = self.ep["actions"]
        self.actions_sha = self.ep["actions_sha256"]
        self.n = len(self.actions)
        self.rows = [self._row(t) for t in range(self.n)]

    def _row(self, t):
        r = self.telemetry[t]
        z = r["nav"]
        d = self.details[t] if t < len(self.details) else None
        mode = r.get("mode", "")
        raw = d.get("raw_goal") if d else None
        app = d.get("approach_goal") if d else None
        plan = d.get("planner_goal") if d else None
        rep = z.get("replan_reason")
        if rep is None and d and d.get("replan"):
            for a in reversed(z.get("attempts", [])):
                rep = a.get("reason")
                break
        stop_kind = ""
        if r["action"] == 0:
            if d and d.get("stuck_stop"):
                stop_kind = "TARGET_STUCK_STOP"
            elif d and d.get("normal_stop"):
                stop_kind = "NORMAL_DISTANCE_STOP"
            elif d and d.get("abnormal_stop"):
                stop_kind = "ABNORMAL_STOP"
            else:
                stop_kind = "STOP"
        segtxt = ""
        if d and d.get("segment") is not None and mode == "explore":
            s = self.segments.get(d["segment"])
            if s:
                tag = "tracking"
                if t >= s["end_step"]:
                    tag = s.get("termination_reason", "ended")
                elif s.get("productive_step") is not None and s["productive_step"] <= t:
                    tag = s.get("event") or "productive"
                segtxt = f"seg #{s['segment_id']} [{s['start_step']}..{s['end_step']}] {tag}"
                if s.get("physical"):
                    segtxt += " | physical"
        return dict(
            t=t, mode=mode, action=int(r["action"]),
            action_name=r.get("action_name") or ACTION.get(int(r["action"]), "?"),
            status=z.get("status", ""), goal_type=(d.get("goal_type") if d else
                                                   ("object" if mode == "navigate" else "frontier")),
            raw_state=(d.get("raw_state") if d else ""),
            raw_dist=(raw or {}).get("distance_to_robot"),
            raw_xy=(raw or {}).get("xy"),
            approach_reason=(app or {}).get("goal_validity_reason"),
            approach_dist=(app or {}).get("distance_to_robot"),
            approach_xy=(app or {}).get("xy"),
            planner_reason=(plan or {}).get("goal_validity_reason"),
            planner_xy=(plan or {}).get("xy"),
            replan=bool(rep), replan_reason=rep or "",
            stop_kind=stop_kind,
            queue="".join("SFLR"[a] if a < 4 else "?" for a in (z.get("sequence") or [])[:6]) or "-",
            remaining=z.get("remaining_actions"),
            progress=z.get("progress_m"),
            leg_fallback=bool(z.get("legacy_fallback")),
            segment=segtxt,
            raw_invalid=bool(d and d.get("raw_invalid")),
            planner_invalid=bool(d and d.get("planner_invalid")),
            normal_stop=bool(d and d.get("normal_stop")),
            abnormal_stop=bool(d and d.get("abnormal_stop")),
            stuck_stop=bool(d and d.get("stuck_stop")),
        )

    def compact_lines(self, t, ended=False):
        if not self.rows:
            return ["no data", ""]
        r = self.rows[min(max(t, 0), len(self.rows) - 1)]
        app = "-" if r["approach_reason"] is None else str(r["approach_reason"])
        app += f"({short(r['approach_dist'])}m)" if r["approach_dist"] is not None else ""
        plan = r["planner_reason"] or "-"
        rep = r["replan_reason"] or "-"
        l1 = (f"t={r['t']:03d} {r['mode'][:4].upper()} {r['action_name'][:4]} | "
              f"raw:{r['raw_state']}({short(r['raw_dist'])}m) | app:{app} | plan:{plan}")
        l2 = f"repl:{rep} | status:{r['status'] or '-'}"
        if r["stop_kind"]:
            l2 += f" | stop:{r['stop_kind']}"
        if ended:
            l1 = f"ENDED @{r['t']:03d} | " + l1
        return [l1, l2]

    def detail_lines(self, t, ended=False):
        if not self.rows:
            return ["no data"]
        r = self.rows[min(max(t, 0), len(self.rows) - 1)]
        raw = f"{r['raw_state']}  d={short(r['raw_dist'])} m"
        app = f"{r['approach_reason'] or 'not generated'}  d={short(r['approach_dist'])} m"
        plan = r["planner_reason"] or "n/a"
        stop = r["stop_kind"] if r["stop_kind"] else ("running" if not ended else "episode ended")
        lines = [
            f"STEP {r['t']:03d} / 500   {r['mode'].upper():9s}   {r['action_name']}",
            f"Goal type: {r['goal_type']}   Status: {r['status'] or '-'}",
            f"Raw Goal: {raw}" + ("  [INVALID]" if r["raw_invalid"] else ""),
            f"Approach Goal: {app}",
            f"Planner Goal: {plan}" + ("  [INVALID]" if r["planner_invalid"] else ""),
            f"Replan: {'YES ' + r['replan_reason'] if r['replan'] else 'no'}",
            f"Queue: {r['queue']}   Remaining: {r['remaining']}   Progress: {short(r['progress'])} m",
            f"Stop: {stop}",
            r["segment"] or "Frontier segment: n/a",
            f"Legacy fallback: {'YES' if r['leg_fallback'] else 'no'}",
        ]
        return lines

    def static_summary(self, t):
        r = self.rows[min(t, len(self.rows) - 1)]
        return (f"{self.g}: steps={self.ep['steps']} success={int(self.ep['success'])} "
                f"spl={self.ep['spl']:.3f} collisions={self.ep['collision_count']} "
                f"actions_sha={self.actions_sha[:12]}…")


DATA_CACHE = {}


def get_data(g, i):
    key = (g, i)
    if key not in DATA_CACHE:
        DATA_CACHE[key] = MethodData(g, i)
    return DATA_CACHE[key]


def read_frames(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield f
    cap.release()


def make_writer(path, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    w = ff.write_frames(str(path), size, fps=FPS, pix_fmt_in="bgr24",
                        pix_fmt_out="yuv420p", codec="libx264",
                        macro_block_size=1, quality=None,
                        output_params=["-preset", "ultrafast", "-crf", "24",
                                       "-threads", "2", "-movflags", "+faststart"])
    w.send(None)
    return w


def verify_video(path, expected_frames, expected_size):
    gen = ff.read_frames(str(path), pix_fmt="bgr24", input_params=["-threads", "2"],
                         output_params=["-threads", "1"])
    info = next(gen)
    if tuple(info["size"]) != tuple(expected_size):
        raise RuntimeError(f"size mismatch {path}: {info['size']} != {expected_size}")
    if info.get("codec") != "h264" or "yuv420p" not in info.get("pix_fmt", ""):
        raise RuntimeError(f"codec mismatch {path}: {info.get('codec')} {info.get('pix_fmt')}")
    n = 0
    nonblank = 0
    for j, buf in enumerate(gen):
        img = np.frombuffer(buf, "B").reshape(expected_size[1], expected_size[0], 3)
        if j in (0, expected_frames // 2, expected_frames - 1):
            if float(img.std()) > 5:
                nonblank += 1
        n += 1
    if n != expected_frames:
        raise RuntimeError(f"decode mismatch {path}: {n} != {expected_frames}")
    if nonblank < min(3, expected_frames):
        raise RuntimeError(f"blank sample frames {path}")
    return dict(width=expected_size[0], height=expected_size[1], frames=n,
                decoded_frames=n, decode_ok=True, codec=info.get("codec"),
                pix_fmt=info.get("pix_fmt"), video_sha256=sha(path))


def panel(f, title, bottom, ended_text=None, size=(960, 540)):
    """Scale a checked 1600x900 panel and add title/status overlays."""
    img = cv2.resize(f, size, interpolation=cv2.INTER_AREA)
    h, w = size[1], size[0]
    cv2.rectangle(img, (0, 0), (w, 27), BG, -1)
    put(img, title, 8, 20, .56, INK, 1, w - 16)
    lines = bottom if isinstance(bottom, (list, tuple)) else [bottom]
    bar = 16 + 19 * len(lines)
    cv2.rectangle(img, (0, h - bar), (w, h), BG, -1)
    for j, line in enumerate(lines):
        put(img, line, 8, h - bar + 17 + j * 19,
            .44, INK if not ended_text else ACCENT, 1, w - 16)
    if ended_text:
        (tw, _), _ = cv2.getTextSize(ascii_text(ended_text), 0, .72, 2)
        x0 = max(0, (w - tw) // 2 - 12)
        cv2.rectangle(img, (x0, h // 2 - 26), (min(w, x0 + tw + 24), h // 2 + 8), (0, 0, 0), -1)
        put(img, ended_text, x0 + 12, h // 2, .72, ACCENT, 2)
    return img


def info_card(lines, size=(960, 540), heading=None, sub=None, mono=1.0):
    w, h = size
    img = np.full((h, w, 3), (18, 24, 33), np.uint8)
    cv2.rectangle(img, (0, 0), (w, 6), (45, 120, 190), -1)
    y = 42
    if heading:
        put(img, heading, 22, y, .70 if w < 600 else .82, INK, 2, w - 44)
        y += 38
    if sub:
        put(img, sub, 22, y, .50, DIM, 1, w - 44)
        y += 30
    for i, line in enumerate(lines):
        color = ACCENT if any(k in str(line) for k in ("ENDED", "STOP", "INVALID", "Replan: YES")) else INK
        put(img, str(line), 22, y + i * 34, .62 * mono, color, 1, w - 44)
    return img


def panel_title(g, i):
    return f"{SHORT.get(g, g)} | task {i:02d}"


def build_video(spec):
    out = Path(spec["out"])
    if out.exists():
        return dict(skipped=True, out=str(out))
    methods = spec["methods"]
    i = spec["task"]
    start = int(spec.get("start", 0))
    end = spec.get("end")
    caption = spec.get("caption")
    layout = spec.get("layout") or ("single" if len(methods) == 1 else
                                    ("two" if len(methods) == 2 else "four"))
    datas = [get_data(g, i) for g in methods]
    checked_jsons = []
    lengths = []
    for g, d in zip(methods, datas):
        cj = json.loads((CHECKED / f"{g}_task{i:02d}.json").read_text())
        if cj["actions"] != d.actions_sha or cj["frames"] != d.n:
            raise RuntimeError(f"checked metadata mismatch {g} task {i}")
        checked_jsons.append(cj)
        lengths.append(d.n)
    if end is None or end > max(lengths) - 1:
        end = max(lengths) - 1
    n_frames = end - start + 1
    if layout == "single":
        size = (1920, 1080)
    elif layout == "four":
        size = (1920, 1120 if caption else 1080)
    else:
        size = (1920, 1080)
    writer = make_writer(out, size)
    caps = [cv2.VideoCapture(str(source_video(g, i))) for g in methods]
    if not all(c.isOpened() for c in caps):
        raise RuntimeError(f"cannot open sources for {out}")
    lasts = [None] * len(methods)
    frames_done = 0
    for t in range(0, end + 1):
        frames = []
        for k, cap in enumerate(caps):
            ok, f = cap.read()
            if ok:
                lasts[k] = f
            else:
                f = lasts[k]
                if f is None:
                    raise RuntimeError(f"empty source {methods[k]} task {i}")
            frames.append(f)
        if t < start:
            continue
        ended = [t >= lengths[k] for k in range(len(methods))]
        if layout == "four":
            canvas = np.full((size[1], size[0], 3), BG, np.uint8)
            y0 = 0
            if caption:
                cv2.rectangle(canvas, (0, 0), (size[0], 40), BG, -1)
                put(canvas, caption, 14, 28, .66, ACCENT, 2, size[0] - 28)
                y0 = 40
            for k, g in enumerate(methods):
                d = datas[k]
                title = panel_title(g, i)
                if ended[k]:
                    title += f"  ENDED @{d.n}"
                p = panel(frames[k], title, d.compact_lines(t, ended[k]),
                          f"ENDED @ step {d.n - 1}" if ended[k] else None, (960, 540))
                x = (k % 2) * 960
                y = y0 + (k // 2) * 540
                canvas[y:y + 540, x:x + 960] = p
                if k % 2 == 0:
                    canvas[y:y + 540, x + 958:x + 962] = (230, 230, 230)
                if k < 2:
                    canvas[y + 538:y + 542, x:x + 960] = (230, 230, 230)
        elif layout == "two":
            canvas = np.full((size[1], size[0], 3), (12, 16, 22), np.uint8)
            for k, g in enumerate(methods):
                d = datas[k]
                title = panel_title(g, i)
                if ended[k]:
                    title += f"  ENDED @{d.n}"
                p = panel(frames[k], title, d.compact_lines(t, ended[k]),
                          f"ENDED @ step {d.n - 1}" if ended[k] else None, (960, 540))
                canvas[0:540, k * 960:(k + 1) * 960] = p
                head = SHORT.get(g, g)
                sub = (f"task {i:02d} | {d.ep.get('target_category', '')} | "
                       f"{'ENDED' if ended[k] else 'action clock ' + str(t)} · "
                       f"success={int(d.ep['success'])} spl={d.ep['spl']:.3f} "
                       f"steps={d.ep['steps']} collisions={d.ep['collision_count']}")
                card = info_card(d.detail_lines(t, ended[k]), (960, 540), head, sub)
                canvas[540:1080, k * 960:(k + 1) * 960] = card
                if k == 0:
                    canvas[:, 958:962] = (230, 230, 230)
                canvas[538:542, :] = (230, 230, 230)
        else:  # single diagnostic layout
            canvas = np.full((size[1], size[0], 3), (12, 16, 22), np.uint8)
            cv2.rectangle(canvas, (0, 0), (size[0], 60), BG, -1)
            put(canvas, caption or panel_title(methods[0], i), 16, 40, .82, ACCENT, 2, size[0] - 32)
            g = methods[0]
            d = datas[0]
            title = panel_title(g, i) + (f"  ENDED @{d.n}" if ended[0] else "")
            p = panel(frames[0], title, d.compact_lines(t, ended[0]),
                      f"ENDED @ step {d.n - 1}" if ended[0] else None, (1440, 810))
            canvas[60:870, 0:1440] = p
            head = SHORT.get(g, g)
            sub = (f"task {i:02d} | {d.ep.get('target_category', '')} | "
                   f"success={int(d.ep['success'])} spl={d.ep['spl']:.3f} steps={d.ep['steps']}")
            card = info_card(d.detail_lines(t, ended[0]), (480, 810), head, sub, mono=.85)
            canvas[60:870, 1440:1920] = card
            canvas[:, 1438:1442] = (230, 230, 230)
            cv2.rectangle(canvas, (0, 872), (1920, 1080), BG, -1)
            notes = spec.get("notes") or []
            put(canvas, f"step {t:03d}/{d.n - 1:03d}   action clock 8 fps   source actions sha256 {d.actions_sha[:24]}…",
                18, 904, .58, INK, 1, 1880)
            for j, line in enumerate(notes[:4]):
                put(canvas, line, 18, 940 + j * 30, .56, DIM, 1, 1880)
            put(canvas, d.static_summary(t), 18, 1062, .48, DIM, 1, 1880)
        writer.send(canvas)
        frames_done += 1
    for c in caps:
        c.release()
    writer.close()
    v = verify_video(out, frames_done, size)
    # Contact sheet for visual sanity (first/mid/last).
    cap = cv2.VideoCapture(str(out))
    picks = []
    for want in [0, frames_done // 2, frames_done - 1]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, want)
        ok, img = cap.read()
        if ok:
            picks.append(cv2.resize(img, (640, int(640 * size[1] / size[0])),
                                    interpolation=cv2.INTER_AREA))
    cap.release()
    CHECKED_OUT.mkdir(parents=True, exist_ok=True)
    if picks:
        cv2.imwrite(str(CHECKED_OUT / f"{out.stem}.jpg"), np.vstack(picks))
    sources = []
    for g, d, cj in zip(methods, datas, checked_jsons):
        lo, hi = start, min(end, d.n - 1)
        clip_bytes = bytes(int(a) for a in d.actions[lo:hi + 1])
        sources.append(dict(
            method=g, task=i,
            source_video=str(source_video(g, i).relative_to(ROOT)),
            source_video_sha256=sha(source_video(g, i)),
            source_frames=int(cj["frames"]),
            source_actions_sha256=d.actions_sha,
            source_steps=d.n, source_success=float(d.ep["success"]),
            source_spl=float(d.ep["spl"]),
            clip_start_step=lo, clip_end_step=hi,
            clip_actions_sha256=hashlib.sha256(clip_bytes).hexdigest(),
            clip_frames=hi - lo + 1,
            ended_early=bool(hi < end),
        ))
    meta = dict(
        video=str(out.relative_to(ROOT)), kind=spec["kind"], task=i,
        title=spec.get("title") or caption or out.stem,
        caption=caption, frames=frames_done, fps=FPS,
        clip_start_step=start, clip_end_step=end,
        sources=sources, checked=checked_jsons, verification=v,
        notes=spec.get("notes") or [],
    )
    META.mkdir(parents=True, exist_ok=True)
    (META / (out.stem + ".json")).write_text(json.dumps(meta, indent=2))
    print("DONE", out.name, frames_done, source_sizes if False else "", flush=True)
    return meta


def specs():
    tasks = [0, 1, 4, 7, 8, 11, 12, 14, 17, 18, 20, 21]
    out = []
    comp = MP4 / "comparisons"
    for i in tasks:
        out.append(dict(kind="comparison", task=i, methods=["N0", "N1", "N2", "N3_full"],
                        out=comp / f"task_{i:02d}_compare_N0_N1_N2_N3.mp4",
                        title="N0 vs N1 vs N2 vs N3-B, synchronized action clock"))
        out.append(dict(kind="comparison", task=i, methods=["N2L", "N3_full"],
                        out=comp / f"task_{i:02d}_compare_N2L_N3.mp4",
                        title="N2-L SCAN LiDAR vs N3-B Discrete, synchronized action clock"))
        out.append(dict(kind="comparison", task=i, methods=["N3_raw", "N3_full"],
                        out=comp / f"task_{i:02d}_compare_N3raw_N3full.mp4",
                        title="N3-Raw direct vs N3-B full lifecycle, synchronized action clock"))
    for i in [7, 8, 14, 21]:
        out.append(dict(kind="comparison", task=i,
                        methods=["N3_A", "N3_full", "N3_C", "N3_raw"],
                        out=comp / f"task_{i:02d}_compare_N3_ablation.mp4",
                        title="N3 goal-resolver ablation: A legacy / B Explore / C dual / Raw"))
    diag = MP4 / "diagnostics"
    out += [
        dict(kind="diagnostic", task=7, methods=["N1", "N2", "N3_A", "N3_C"],
             out=diag / "diag_task07_sofa_goal_validity.mp4",
             caption="Task 07 sofa: raw target (-14.54,-0.95) is inflated/not known-free; N1 stops with target_stuck_stop at 1.87 m; N2 uses it as local goal while lookahead is known-free; N3 resolver rejects/guards invalid goals"),
        dict(kind="diagnostic", task=8, methods=["N1", "N2", "N2L", "N3_full"],
             start=315, end=380,
             out=diag / "diag_task08_toilet_goal_validity.mp4",
             caption="Task 08 toilet t≈356: N1 raw frontier unknown -> approach known-free; N2 local target in RGB-D occupied cell (N2 uses independent SCAN map); N3 resolver keeps planner goal valid"),
        dict(kind="diagnostic", task=17, methods=["N3_full"], start=20, end=65,
             out=diag / "diag_physical_reached_N3_full_task17.mp4",
             caption="Frontier PHYSICAL_REACHED: N3-B reaches raw anchor within 0.118 m (segment 29-53, task 17)",
             notes=["Real formal closed-loop trajectory; offline goal audit overlay.",
                    "Segment 3 of N3-B: min distance to raw frontier = 0.118 m; productive advance also recorded.",
                    "No GT was used online."]),
        dict(kind="diagnostic", task=18, methods=["N3_full"], start=305, end=338,
             out=diag / "diag_productive_completion_N3_full_task18.mp4",
             caption="PRODUCTIVE_INVALIDATION without physical reach: +0.718 m² newly known area inside frozen frontier support (task 18)",
             notes=["Raw anchor was never reached; completion is justified by new RGB-D geometry in Omega_f.",
                    "This is the case legacy Frontier Reach cannot count."]),
        dict(kind="diagnostic", task=8, methods=["N2"], start=434, end=468,
             out=diag / "diag_map_invalidation_N2_task08.mp4",
             caption="MAP_INVALIDATION: the tracked frontier disappears due to map change/object switch, not a navigation failure (N2 task 08)",
             notes=["Segment 13: steps 440-463; termination reason MAP_INVALIDATION.",
                    "Not counted as physical/approaching success and not counted as controller failure."]),
        dict(kind="diagnostic", task=7, methods=["N3_full"], start=90, end=140,
             out=diag / "diag_goal_unreachable_N3_full_task07.mp4",
             caption="GOAL_UNREACHABLE reported by Reachable Goal Resolver / discrete planner (N3-B task 07, segment 6)",
             notes=["Resolver/planner refuses an invalid frontier target; no silent PointNav/SCAN fallback.",
                    "This is a reported planner/resolver failure, not a successful arrival."]),
        dict(kind="diagnostic", task=8, methods=["N0"], start=0, end=70,
             out=diag / "diag_pointnav_oscillation_N0_task08.mp4",
             caption="PointNav turn alternation / oscillation on task 08 (LRL / RLRL at steps 21-23)",
             notes=["N0 PointNav trigger condition in formal run; no N3 fallback."]),
        dict(kind="diagnostic", task=8, methods=["N1"], start=180, end=260,
             out=diag / "diag_n1_turn_oscillation_N1_task08.mp4",
             caption="N1 A* lookahead periodic LRL limit cycle on task 08 (19 LRL triples)",
             notes=["Continuous-polyline lookahead converted to discrete turns; alternating L/R at ~16-step period."]),
        dict(kind="diagnostic", task=4, methods=["N2"], start=215, end=300,
             out=diag / "diag_scan_timeout_recovery_N2_task04.mp4",
             caption="SCAN timeout + geometric scan/escape recovery loop in task 04 narrow area (frames 215-300)",
             notes=["Real N2 RGB-D SCAN-Planner closed-loop; 26 scan timeouts and 376 recovery steps over episode.",
                    "Geometric scan/escape markers come from frozen N2 adapter."]),
        dict(kind="diagnostic", task=11, methods=["N3_full"],
             out=diag / "diag_n3_detour_success_N3_full_task11.mp4",
             caption="N3-B successful detour + object approach on task 11 (success=1, SPL=0.36)",
             notes=["Discrete action planner follows RGB-D known-BEV path hold and hands off to original PointNav object approach."]),
    ]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None,
                    help="substring filter on output basename")
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args()
    todo = specs()
    if args.only:
        todo = [s for s in todo if any(x in s["out"].name for x in args.only)]
    metas = []
    with cf.ThreadPoolExecutor(args.jobs) as pool:
        futs = {pool.submit(build_video, s): s for s in todo}
        for f in cf.as_completed(futs):
            try:
                metas.append(f.result())
            except Exception as e:
                print("FAILED", futs[f]["out"], repr(e), flush=True)
                raise
    print("BUILT", len(metas))


if __name__ == "__main__":
    main()
