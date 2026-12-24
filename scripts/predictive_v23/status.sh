#!/bin/bash
cd /media/user/data1/carl/workspace3/bamos_vlfm
/home/carl/miniforge3/envs/vlfm/bin/python - <<'PY'
import json,collections
from pathlib import Path
p=Path('results/predictive_v23/progress.json')
s=json.loads(p.read_text()) if p.exists() else {}
print(dict(collections.Counter(v if isinstance(v,str) else v['status'] for v in s.values())))
print('Running',*[k for k,v in s.items() if v=='running'])
print('Final status exists',Path('results/predictive_v23/FINAL_STATUS.json').exists())
PY
