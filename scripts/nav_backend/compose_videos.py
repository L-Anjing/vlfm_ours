#!/usr/bin/env python3
"""Compose side-by-side N0/N1 comparison MP4 from real closed-loop panel videos."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def compose(n0_path, n1_path, out_path, title=None, fps=8.0):
    cap0 = cv2.VideoCapture(str(n0_path))
    cap1 = cv2.VideoCapture(str(n1_path))
    if not cap0.isOpened() or not cap1.isOpened():
        raise RuntimeError("could not open input videos")
    ok0, f0 = cap0.read()
    ok1, f1 = cap1.read()
    if not ok0 or not ok1:
        raise RuntimeError("empty input video")
    h, w = f0.shape[:2]
    if f1.shape[:2] != (h, w):
        f1 = cv2.resize(f1, (w, h))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             float(fps), (w * 2, h + 28))
    if not writer.isOpened():
        raise RuntimeError("MP4 encoder unavailable")
    frames = 0
    last0, last1 = f0, f1
    while ok0 or ok1:
        if ok0:
            last0 = f0
        if ok1:
            last1 = f1
        header = np.full((28, w * 2, 3), (20, 22, 28), dtype=np.uint8)
        text = title or "N0 PointNav (left) vs N1 A* Lookahead (right)"
        cv2.putText(header, text[:150], (10, 19), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (245, 245, 245), 1, cv2.LINE_AA)
        body = np.hstack([last0, last1])
        body[:, w - 1:w + 1] = (250, 250, 250)
        writer.write(np.vstack([header, body]))
        frames += 1
        ok0, f0 = cap0.read()
        ok1, f1 = cap1.read()
    cap0.release()
    cap1.release()
    writer.release()
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n0", required=True)
    ap.add_argument("--n1", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default=None)
    ap.add_argument("--fps", type=float, default=8.0)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"Refusing to overwrite {out}")
    frames = compose(args.n0, args.n1, out, title=args.title, fps=args.fps)
    # Decode check.
    cap = cv2.VideoCapture(str(out))
    n = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        n += 1
    cap.release()
    if n != frames:
        raise SystemExit(f"decode mismatch {n} != {frames}")
    print(json.dumps(dict(out=str(out), frames=frames)))


if __name__ == "__main__":
    main()
