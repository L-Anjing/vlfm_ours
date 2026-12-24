from pathlib import Path
import hashlib,json
R=Path.cwd();D=R/'results/predictive_v23'
files=list((R/'vlfm/predictive_exploration').glob('*.py'))+list((R/'scripts/predictive_v23').glob('*.py'))+[R/'vlfm/navigation/discrete_b2.py',R/'results/nav_backend_n3/manifest_n3.json']
manifest=dict(seed=100,budget=500,workers=2,single_methods=list('EFGHD'),single_tasks=[0,1,4,7,8,11,12,14,17,18,20,21],multi_methods=list('CEFGH'),multi_tasks=list(range(18)),single_runs=60,multi_runs=90,history=dict(A='results/nav_backend',B='results/nav_backend_n3/N1c',C='results/nav_backend_n3b2'),parameters=dict(horizon=10,top_k=5,epsilon=.01,soft_weight=.015,g0=5,cooldown=50),evidence='BEV observation-quality proxy on camera ray coverage, pose-group deduplicated; not calibrated PD and not the historical height-band surface E',hashes={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
p=D/'manifest.json'
if p.exists():assert json.loads(p.read_text())==manifest,'frozen code/config changed'
else:p.write_text(json.dumps(manifest,indent=2))
