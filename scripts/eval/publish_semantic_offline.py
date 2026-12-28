"""Publish frozen Uniform diagnostics from existing three-panel frames, without Habitat or BLIP inference."""
from __future__ import annotations

import csv
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.eval.evaluate_offline_semantic_decisions import (
    ACTIVE, CACHE, OUT, QUERIES, ROOT, lines, require, write_json,
)
from scripts.eval.score_cached_semantic_decisions import (
    BASE, EXTENDED, MATCHED, active_probe, alternatives, penalized, previous_goals, sha,
)

SUITE = "semantic_offline_eval_2026-12-27"
DEST = ACTIVE / SUITE / "frozen_uniform"
QUERY = "Abstract Context"
JOURNAL = ROOT / "docs/UPDATE.md"


def selection(decision, last, scale):
    """Display raw Uniform and offline scoring alternatives. Never change a recorded action."""
    column = QUERIES.index(QUERY)
    def choices(context):
        result = {}
        for name, scores, *_ in alternatives(context, .5, None, scale):
            result[name] = int(scores[column].argmax())
            if name == EXTENDED:
                break
        return result
    raw = choices(decision)
    held = choices(penalized(decision, active_probe(decision, last)))
    return raw, held


def projection(renderer, row, steps):
    """Use the same episode crop, including GT marker positions, as the source renderer."""
    gt = json.loads((ACTIVE / "gt_instances_cache.json").read_text())
    objects = gt[Path(row["scene_id"]).name + "::" + row["episode_id"]]
    points = [s["pose_xy"] for s in steps] + [obj["center_episodic"][:2] for obj in objects]
    for record in steps:
        info = record.get("nbv_decision") or {}
        points.extend(info[k] for k in ("chosen_goal_xy", "target_xy") if info.get(k) is not None)
    grid = renderer.ObstacleMap(.61, .88, .18, area_thresh=1.5)
    width, height = renderer.PANEL_W, renderer.PANEL_H
    top, bottom, left, right = renderer._compute_isotropic_crop(grid, points, width/height)
    def pixel(xy):
        x, y = grid._xy_to_px(np.array([xy]))[0]
        return (round((x-left)/(right-left-1)*(width-1)), round((bottom-1-y)/(bottom-top-1)*(height-1)))
    return pixel


def draw(renderer, frame, step, row, tag, diagnostic, pixel):
    import cv2
    height, width = renderer.PANEL_H, renderer.PANEL_W
    bar = frame[height:]
    bar[:] = (24, 21, 19)
    renderer._draw_legend_row(bar, 124)
    ink = (245, 244, 242)
    cyan, amber, mint = (255, 212, 95), (70, 199, 255), (173, 241, 121)

    def text(label, x, y, limit, color, size=.54):
        length = cv2.getTextSize(label, 0, size, 1)[0][0]
        cv2.putText(bar, label, (x, y), 0, min(size, size*limit/max(1, length)), color, 1, cv2.LINE_AA)

    info = step.get("nbv_decision") or {}
    t = step["step"]
    text(f"Frozen Uniform   /   {tag}    Ep {int(row['ep_idx']):02d}   {row['target_category']}     "
         f"Step {t:03d} / 499   {renderer.ACTION_SHORT[step['action']]}", 14, 31, 548, ink, .6)
    text(f"Executed   {info.get('decision', step['mode']).replace('_',' ')}    |    "
         f"{info.get('reason','').replace('_',' ')}", 14, 69, 548, mint)
    text("OFFLINE ONLY    /    Abstract Context    /    Regional + Extrapolation", 590, 31, 735, cyan, .59)
    text(f"Final   AUC {float(row['mt_auc']):.3f}    TP {row['n_tp']}/{row['n_gt']}    FP {row['n_fp']}",
         1350, 31, 360, amber)
    if diagnostic is None:
        text("No retained branch decision at this step", 590, 69, 740, ink)
    else:
        decision, raw, held = diagnostic
        branch = raw[EXTENDED]
        confidence = decision["confidence"][branch]
        changed = branch != raw["Uniform"]
        # Index labels denote positions within this single snapshot, never persistent frontier IDs.
        label = (f"Snapshot {decision['step']:03d}    |    Uniform #{raw['Uniform']+1}    "
                 f"Gain-matched #{raw[MATCHED]+1}    Extrapolated #{branch+1}    "
                 f"Support {confidence:.2f}    |    With hold #{held[EXTENDED]+1}    "
                 f"{'FLIP' if held[EXTENDED]!=held['Uniform'] else 'SAME'}")
        text(label, 590, 69, 1115, amber if changed else ink, .58)
        if t == decision["step"]:
            panel = frame[:height, width:2*width]
            for k, anchor in enumerate(decision["anchors"]):
                x, y = pixel(anchor)
                if not (0 <= x < width and 0 <= y < height):
                    continue
                color = amber if changed and k == branch else cyan
                if k == branch:
                    cv2.circle(panel, (x, y), 13, (36, 33, 28), 4, cv2.LINE_AA)
                    cv2.circle(panel, (x, y), 13, color, 2, cv2.LINE_AA)
                tx, ty = min(x+10, width-35), min(max(20, y-9), height-5)
                cv2.putText(panel, f"#{k+1}", (tx, ty), 0, .46, (32, 28, 18), 4, cv2.LINE_AA)
                cv2.putText(panel, f"#{k+1}", (tx, ty), 0, .46, color, 1, cv2.LINE_AA)


def verify(path, count):
    import cv2
    from scripts.eval.post_eval_method import verify_diagnostic_video_convention
    ok, meta = verify_diagnostic_video_convention(path)
    require(ok and meta["frames"] == count and meta["fps"] == 10., f"invalid media: {path}")
    reader = cv2.VideoCapture(str(path))
    decoded = 0
    try:
        while True:
            ok, frame = reader.read()
            if not ok:
                break
            require(frame.shape == (576, 1728, 3), "incorrect video dimensions")
            if decoded in (0, count//2, count-1):
                require(all(part.std() > 4 for part in np.split(frame[:432], 3, axis=1))
                        and frame[535:].std() > 8, "blank panel or legend")
            decoded += 1
    finally:
        reader.release()
    require(decoded == count, f"incomplete decode {decoded}/{count}")
    return dict(**meta, decoded=decoded, sha256=sha(path))


def render(row, tag, frozen, scale, old):
    import cv2
    import imageio_ffmpeg
    from scripts.eval import diagnostic_video_renderer as renderer
    index = int(row["ep_idx"])
    steps_file = BASE / "episodes" / f"ep_{index:03d}" / "steps.jsonl"
    require(sha(steps_file) == frozen["trace_hash"], "different trajectory")
    steps = lines(steps_file)
    folder = CACHE / f"episode_{index:02d}"
    decisions_file = folder / "decisions.json.gz"
    with gzip.open(decisions_file) as stream:
        decisions = json.load(stream)["decisions"]
    require(len(decisions) == frozen["decisions"] and len(steps) == 500, "incomplete cache")
    source = next((BASE / "videos").glob(f"*_{tag}_ep{index:02d}_*.mp4"))
    target = DEST / "videos" / f"frozen_uniform_{tag}_ep{index:02d}_{row['target_category'].replace(' ','_')}.mp4"
    signature = [sha(source), sha(decisions_file), sha(Path(__file__)), scale, QUERY]
    if old.get("inputs") == signature and target.exists() and sha(target) == old["sha256"]:
        try:
            return {**old, **verify(target, len(steps))}
        except ValueError:
            pass
    previous = previous_goals(steps)
    diagnostics = {d["step"]: (d, *selection(d, previous[d["step"]], scale)) for d in decisions}
    raw_changes = [t for t, (_, raw, _) in diagnostics.items() if raw["Uniform"] != raw[EXTENDED]]
    held_changes = [t for t, (_, _, held) in diagnostics.items() if held["Uniform"] != held[EXTENDED]]
    pixel = projection(renderer, row, steps)
    temp = CACHE / target.name
    reader = cv2.VideoCapture(str(source))
    require(reader.isOpened() and reader.get(cv2.CAP_PROP_FPS) == 10, "missing canonical source video")
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [ffmpeg, "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", "1728x576", "-r", "10", "-i", "-", "-an", "-c:v", "libx264", "-threads", "4",
               "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temp)]
    diagnostic = None
    max_error = 0.
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as writer:
            for t, step in enumerate(steps):
                ok, frame = reader.read()
                require(ok and step["step"] == t and frame.shape == (576, 1728, 3), "misaligned video")
                with np.load(folder / "frames" / f"{t:03d}.npz") as stored:
                    rgb = stored["rgb"]
                require(np.array_equal(rgb[30::60,40::80], step["rgb_fp"]), f"RGB fingerprint mismatch {t}")
                ref = cv2.resize(rgb, (576,432), interpolation=cv2.INTER_AREA)
                error = float(np.median(cv2.absdiff(frame[40:430,:575], ref[40:430,:575,::-1])))
                max_error = max(max_error, error)
                require(error < 14., f"source frame mismatch {t}")
                if t in diagnostics:
                    diagnostic = diagnostics[t]
                if diagnostic and t - diagnostic[0]["step"] >= 10:
                    diagnostic = None
                draw(renderer, frame, step, row, tag, diagnostic, pixel)
                writer.stdin.write(frame.tobytes())
            require(not reader.read()[0], "extra source frames")
        require(writer.returncode == 0, "H.264 encoding failed")
    finally:
        reader.release()
    meta = verify(temp, len(steps))
    os.replace(temp, target)
    return dict(**meta, path=str(target), episode=index, inputs=signature, source=str(source),
                action_sha256=hashlib.sha256(bytes(r["action"] for r in steps)).hexdigest(),
                max_median_rgb_error=max_error, stateless_flip_steps=raw_changes, stateful_flip_steps=held_changes,
                decisions=len(decisions), status="verified")


def backfill(path, results):
    """Update only the result below each exact study entry, preserving unrelated edits."""
    before = path.read_text()
    lines = before.splitlines(keepends=True)
    for (date, method), result in results.items():
        indices = []
        current_date = None
        for i, line in enumerate(lines):
            if line.startswith("## "):
                current_date = line[3:].strip()
            if current_date == date and line.startswith("### ") and line.rstrip().endswith(f"`{method}`"):
                indices.append(i)
        require(len(indices) == 1, f"Missing or duplicate method on {date}: {method}")
        start = indices[0] + 1
        end = next((i for i in range(start, len(lines)) if lines[i].startswith("#")), len(lines))
        matches = [i for i in range(start, end) if lines[i].startswith("**结果**")]
        require(len(matches) <= 1, "Duplicate results in method entry")
        text = "**结果**　" + result + "\n"
        if matches:
            lines[matches[0]] = text
        else:
            require(any(line.strip() for line in lines[start:end]), "Missing change description")
            lines[end:end] = ([] if not lines[end-1].strip() else ["\n"]) + [text, "\n"]
    after = "".join(lines)
    if after != before:
        require(path.read_text() == before, "UPDATE changed while publishing")
        temp = path.with_suffix(".md.tmp")
        temp.write_text(after)
        os.replace(temp, path)


def journal_results(summary, rows):
    primary = summary["MT-17"]
    direct, context = [primary["prompts"][name]["utility"]["Pure Context"]
                       for name in ("Direct Target", QUERY)]
    extra = summary["Cached decision diagnostics"]
    def delta(rule):
        modes = extra["MT-17"]["All"][rule][QUERY]
        return (modes[EXTENDED]["Branch utility gain"]["mean"]
                - modes[MATCHED]["Branch utility gain"]["mean"])
    name = f"{SUITE}/{DEST.name}"
    return {
        ("2026-12-27", name):
            f"{len(rows)} 条轨迹共 {sum(row['decisions'] for row in rows.values()):,} 个决策，"
            f"MT-17 有 {primary['decisions']:,} 个决策。纯上下文中可比较的 {direct['decisions']:,} 个决策，"
            f"分支效用 PairAcc 为 Direct Target {direct['mean']:.2%}、{QUERY} {context['mean']:.2%}。",
        ("2026-12-28", name):
            f"MT-17 共 {primary['decisions']:,} 个决策。{QUERY} 下区域外推相对增益匹配对照的效用差，"
            f"静态为 {delta('Stateless'):+.5f}，单步滞回为 {delta('Stateful'):+.5f}。"
            f"全局平均绝对增益匹配系数为 {extra['calibration']['constant']:.5f}。",
    }


def load_study():
    frozen = json.loads((OUT/"manifest.json").read_text())
    require(frozen["status"] == "Complete" and len(frozen["completed"]) == 24, "incomplete offline scoring")
    summary = json.loads((OUT/"summary.json").read_text())
    rows = {r["episode"]: r for r in frozen["completed"]}
    require(set(rows) == set(range(24)), "Unexpected frozen episode set")
    hashes = summary["Cached decision diagnostics"]["frozen_snapshot_sha256"]
    for i, row in rows.items():
        require(sha(CACHE/f"episode_{i:02d}/decisions.json.gz") == hashes[str(i)], "snapshot changed")
        require(sha(BASE/f"episodes/ep_{i:03d}/steps.jsonl") == row["trace_hash"], "trajectory changed")
    return frozen, summary, rows


def finalize_study():
    study = load_study()
    backfill(JOURNAL, journal_results(study[1], study[2]))
    return publish(*study)


def publish(frozen, summary, rows):
    """Standalone video publication never edits the research changelog."""
    from scripts.eval.post_eval_method import select_best_worst_episodes
    scale = summary["Cached decision diagnostics"]["calibration"]["constant"]
    with (BASE/"episodes.csv").open() as stream:
        best, worst = select_best_worst_episodes(list(csv.DictReader(stream)))
    (DEST/"videos").mkdir(parents=True, exist_ok=True)
    metadata = {}
    for tag, row in (("WORST", worst), ("BEST", best)):
        index = int(row["ep_idx"])
        require(float(row["mt_auc"]) == rows[index]["frozen_auc"], "score mismatch")
        metadata[tag] = render(row, tag, rows[index], scale, summary.get("videos", {}).get(tag, {}))
        print(tag, metadata[tag]["path"], metadata[tag]["decoded"], "frames", flush=True)
    summary["videos"] = metadata
    write_json(OUT/"summary.json", summary)
    for name in ("summary.json", "episodes.csv", "recall_curves.csv"):
        link = CACHE / ("publish-" + name)
        if link.exists():
            link.unlink()
        os.link(OUT/name, link)
        os.replace(link, DEST/name)
        if link.exists():  # POSIX rename of two names for the same inode is a no-op
            link.unlink()
    write_json(DEST/"manifest.json", dict(frozen, videos=metadata, method="Frozen Uniform",
        video_scope="One executed trajectory set. Offline branch ranks only. Snapshot numbers are step-local.",
        scoring_manifest=str(OUT/"manifest.json")))
    return metadata


if __name__ == "__main__":
    with (CACHE/"study.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        publish(*load_study())
