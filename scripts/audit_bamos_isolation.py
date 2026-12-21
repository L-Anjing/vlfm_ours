"""Read-only source audit against the pre-copy snapshot."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import argparse

root = Path(__file__).resolve().parents[1]
source = root.parent / 'vlfm/vlfm'
out = root / 'results/phase0_baseline'
# Archived baseline inputs are read without extracting the old runs.
def baseline_bytes(name):
    if (out/name).is_file():return (out/name).read_bytes()
    import zipfile
    with zipfile.ZipFile(root/'archives/phase0.zip') as archive:
        return archive.read('results/phase0_baseline/'+name)

parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path)
args = parser.parse_args()
manifest = json.loads(baseline_bytes('source_manifest.json'))
changed = []
for name, expected in manifest.items():
    p = source / name
    actual = 'link:' + os.readlink(p) if p.is_symlink() else hashlib.sha256(
        p.read_bytes()).hexdigest() if p.exists() else 'MISSING'
    if actual != expected: changed.append(name)
status = subprocess.check_output(['git', '-C', str(source), 'status', '--porcelain=v1'],
                                 env={
                                     **os.environ, 'GIT_OPTIONAL_LOCKS': '0'
                                 }).decode()
report = {
    'source_commit':subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD']).decode().strip(),
    'expected_source_commit':json.loads(baseline_bytes('snapshot.json'))['commit'],
    'independent_git_config_inode':(source/'.git/config').stat().st_ino!=(root/'.git/config').stat().st_ino,
    'source':
    str(source),
    'checked_files':
    len(manifest),
    'changed_files':
    changed,
    'git_status_unchanged':
    status == baseline_bytes('source_git_status.txt').decode(),
    'independent_python_inodes':
    all((source / p).stat().st_ino != (root / p).stat().st_ino for p in manifest if p.endswith('.py')),
    'shared_environment_package_list_unchanged':
    baseline_bytes('pip_list.txt') == baseline_bytes('pip_list_after.txt'),
    'original_git_config_unchanged_relative_to_copy': (source / '.git/config').read_text() == ''.join(
        line for line in (root / '.git/config').read_text().splitlines(keepends=True)
        if 'pushurl = DISABLED_BAMOS_NO_UPSTREAM_PUSH' not in line),
    'git_objects_alternates': (root / '.git/objects/info/alternates').exists(),
    'push_url':
    subprocess.check_output(['git', '-C', str(root), 'remote', 'get-url', '--push', 'origin']).decode().strip()
}
destination = args.output or (out / 'final_source_audit.json')
destination.resolve().relative_to(root)
destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
raise SystemExit(bool(changed) or not report['git_status_unchanged'] or not report['independent_python_inodes'] or report['source_commit']!=report['expected_source_commit'] or not report['original_git_config_unchanged_relative_to_copy'])
