"""Serial offline validation of a completed known_near_v2 suite, with no policy-side GT."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
base = root/'results/bayesian_object_map'
parser = argparse.ArgumentParser()
parser.add_argument('--label',required=True)
args = parser.parse_args()
suite = base/'comparison'/args.label
suite.resolve().relative_to((base/'comparison').resolve())
if not (suite/'COMPLETED.json').is_file():
    raise SystemExit('Complete all paired trials before offline evaluation')
os.environ.update(PYTHONDONTWRITEBYTECODE='1', MPLCONFIGDIR=str(root/'runtime/matplotlib'))

def execute(name,*arguments,**kwargs):
    subprocess.run([sys.executable, str(root/'scripts'/name), *arguments],cwd=root,check=True,**kwargs)

(suite/'final').mkdir(exist_ok=True)
for group in ('normal','false_positive','false_negative','mixed_error'):
    directory = suite/group
    pairs = json.loads((directory/'paired.json').read_text())
    assert len(pairs)==24 and all(row['shadow_actions_identical'] for row in pairs)
    for mode, path in json.loads((directory/'inputs.json').read_text()).items():
        run = Path(path)
        if run.name == 'object_v1_baseline':continue
        metadata = json.loads((run/'run_metadata.json').read_text())
        if metadata.get('object_map_revision')!='known_near_v2':raise ValueError(path)
        out = base/'comparison/semantic_verification'/args.label/(group+'_'+mode)
        if not (out/'summary.json').exists():
            print('Verify',run.name,group,flush=True)
            # Suppress verbose renderer diagnostics on success, retain the tail for failures.
            import tempfile
            with tempfile.TemporaryFile(dir=suite) as log:
                try:
                    execute('verify_object_bayes_semantics.py',run,'--output',out,
                            stdout=log,stderr=subprocess.STDOUT)
                except subprocess.CalledProcessError:
                    log.seek(max(0,log.tell()-3000))
                    print(log.read().decode(errors='replace'))
                    raise
        if not (out/'metrics.json').exists():
            execute('analyze_object_bayes_truth.py',run,'--verified',out,'--output',out/'metrics.json')
if not (suite/'final/semantic_summary.json').exists():
    execute('object_bayes_verified_cases.py','--label',args.label)
execute('publish_object_bayes.py','--label',args.label)
