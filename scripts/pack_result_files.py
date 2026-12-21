"""Move explicit, inactive project results into a verified ZIP, preserving project-relative paths."""
from pathlib import Path
import hashlib
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def pack(name, paths):
    output = ROOT / 'archives' / name
    output.resolve().relative_to((ROOT/'archives').resolve())
    files = set()
    for p in paths:
        p = p.absolute()
        p.resolve().relative_to((ROOT/'results').resolve())
        if p.is_symlink() or not p.exists():raise ValueError(p)
        for f in p.rglob('*') if p.is_dir() else [p]:
            if f.is_symlink():raise ValueError(f)
            if f.is_file():files.add(f)
    if not files:raise ValueError('No files')
    fingerprints = {}
    with zipfile.ZipFile(output,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for f in sorted(files):
            key = str(f.relative_to(ROOT))
            b = f.read_bytes()
            fingerprints[key] = hashlib.sha256(b).digest()
            z.writestr(key,b,compress_type=zipfile.ZIP_STORED if f.suffix in ('.gz','.npz','.mp4','.png') else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(output) as z:
        assert set(z.namelist()) == set(fingerprints)
        for key, expected in fingerprints.items():
            if hashlib.sha256(z.read(key)).digest()!=expected:raise IOError(key)
    for key, expected in fingerprints.items():
        if hashlib.sha256((ROOT/key).read_bytes()).digest()!=expected:raise IOError(f'Changed while packing: {key}')
    for f in files:f.unlink()
    for d in sorted({p for f in files for p in f.parents if ROOT/'results' in p.parents},key=lambda p:len(p.parts),reverse=True):
        if d.exists() and not any(d.iterdir()):d.rmdir()
    print(output,len(files),'verified files')
