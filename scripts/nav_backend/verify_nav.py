#!/usr/bin/env python3
"""Offline independent GT verification of detection reports for nav ablation runs."""
import argparse
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/search_v2"))

from omegaconf import OmegaConf
from offline_verify import OfflineRenderer, verify_detection_reports


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(ROOT / "runtime/nav_backend/runs"))
    ap.add_argument("--manifest", default=str(ROOT / "results/nav_backend/manifest.json"))
    ap.add_argument("--backends", nargs="+", choices=["N0", "N1", "N2", "N2L"],
                    default=["N0", "N1", "N2"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    manifest = json.loads(Path(args.manifest).read_text())
    fixture_path = ROOT / manifest["fixture"]
    fixture = json.loads(gzip.decompress(fixture_path.read_bytes()))
    config = OmegaConf.load(ROOT / manifest["base_config"])
    runs_dir = Path(args.runs_dir)
    renderer = OfflineRenderer(config)
    try:
        for backend in args.backends:
            for t in manifest["tasks"]:
                task = int(t["task"])
                run_dir = runs_dir / backend / f"task_{task:02d}"
                if not (run_dir / "telemetry.jsonl").exists():
                    print("VERIFY_SKIP_MISSING", backend, task, run_dir)
                    continue
                out_file = run_dir / "verification.json"
                if out_file.exists() and not args.force:
                    cached = json.loads(out_file.read_text())
                    print("VERIFY_REUSE", backend, task, cached.get("first_verified_step"))
                    continue
                reports = run_dir / "detection_reports_eval.jsonl"
                if not reports.exists() or reports.stat().st_size == 0:
                    rows = []
                else:
                    rows = verify_detection_reports(run_dir, fixture, renderer)
                hits = [int(r["frame_id"]) for r in rows if r.get("hit")]
                first = min(hits) if hits else None
                result = dict(
                    task=task, backend=backend,
                    detection_frames=len(rows),
                    hit_steps=sorted(hits),
                    first_verified_step=first,
                    aligned_frames=sum(1 for r in rows if r.get("aligned")),
                    unknown_frames=sum(1 for r in rows if r.get("unknown")),
                    rows=[dict(frame_id=int(r["frame_id"]), aligned=bool(r["aligned"]),
                               hit=bool(r.get("hit")), unknown=bool(r.get("unknown")))
                          for r in rows],
                )
                out_file.write_text(json.dumps(result, indent=2))
                print("VERIFY", backend, task, first, len(hits), flush=True)
    finally:
        renderer.close()


if __name__ == "__main__":
    main()
