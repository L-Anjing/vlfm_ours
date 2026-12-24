"""Read-only integrity checks for N3-B2 deliverables."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "results/nav_backend_n3b2"
BASE = ROOT / "runtime/nav_n3_b2"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from navdata_b2 import tasks


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    m = json.loads((DEST / "manifest_n3b2.json").read_text())
    bad = []
    for rel, h in m["code"].items():
        if sha(ROOT / rel) != h:
            bad.append(("code", rel))
    for rel, h in m["historical"].items():
        if sha(ROOT / rel) != h:
            bad.append(("historical", rel))
    print("manifest code files", len(m["code"]), "historical files",
          len(m["historical"]), "mismatches", bad)
    assert not bad
    for i in tasks:
        rj = json.loads((BASE / "replay" / f"N3_B2_{i}.json").read_text())
        assert not rj["diff"], (i, rj["diff"])
        assert max(rj["errors"]) == 0, (i, rj["errors"])
        ver = json.loads((BASE / "runs/N3_B2" / f"task_{i:02d}" /
                          "verification.json").read_text())
        ep = json.loads((BASE / "runs/N3_B2" / f"task_{i:02d}" /
                         "episode.json").read_text())
        assert ep["actions_sha256"] == hashlib.sha256(
            bytes(ep["actions"])).hexdigest()
        assert ver["task"] == i
    print("replay diffs 0; verification 12/12; actions sha consistent")
    vi = DEST / "video_index.csv"
    import pandas as pd
    if vi.exists():
        v = pd.read_csv(vi)
        print("videos", len(v), "decode_ok", bool(v.decode_ok.all()),
              "frames match", bool((v.frames == v.decoded_frames).all()))
        for _, row in v[v.category == "comparison"].iterrows():
            meta = json.loads((BASE / "video_meta" / (
                Path(row.video).stem + ".json")).read_text())
            assert meta["verification"]["decode_ok"]
            assert meta["verification"]["frames"] == meta["frames"]
            for g, h in meta["actions_sha256"].items():
                if g == "N3_B2":
                    ep = json.loads((BASE / "runs/N3_B2" /
                                     f"task_{int(meta['task']):02d}" /
                                     "episode.json").read_text())
                    assert h == ep["actions_sha256"]
                else:
                    ep = json.loads((ROOT / "runtime/nav_n3/runs/N3_full" /
                                     f"task_{int(meta['task']):02d}" /
                                     "episode.json").read_text())
                    assert h == ep["actions_sha256"]
        print("comparison action hashes verified")


if __name__ == "__main__":
    main()
