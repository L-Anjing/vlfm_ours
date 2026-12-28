import base64,sys,io
from pathlib import Path
import numpy as np
for line in sys.stdin:
    if not line.startswith("ROSE_CACHE "):continue
    _,i,b=line.split()
    i=int(i)
    assert 0<=i<24
    content=base64.b64decode(b,validate=True)
    with np.load(io.BytesIO(content),allow_pickle=False) as pack:
        assert pack["labels"].shape==(len(pack["t"]),250,250)
    out=Path(f"runtime/cache/effective_memory/rose/rose_{i:02d}.npz")
    with out.open("xb") as f:f.write(content)
    print("Verified",out,flush=True)
