"""Small JSONL helpers for offline evaluation scripts."""
import json
from pathlib import Path


def load_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    out = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def load_episode_records(run_dir):
    run_dir = Path(run_dir)
    if not (run_dir / "COMPLETED.json").exists():
        raise RuntimeError(f"incomplete run: {run_dir}")
    return load_jsonl(run_dir / "episodes.jsonl")
