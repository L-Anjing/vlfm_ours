"""Verify the frozen run, compress diagnostic records, leave videos playable outside the ZIP."""
from history import *
from finalize import check_original
from importlib.metadata import version
def pack():
    man=read(dest/'manifest.json')
    for f,d in man['hashes'].items():assert sha(ROOT/f)==d
    assert sha(ROOT/'results/lidar_v22a/manifest.json')==man['source']
    assert sha(ROOT/'archives/lidar_v22a.zip')=='9e4cd347d8e15307a65fcb031fa815fda60c61f1bc21d88a872c2a29dd5ccb79'
    rec=check_original()
    rec['versions']={k:version(k) for k in ['numpy','scipy','torch','imageio-ffmpeg','pandas','matplotlib']}
    video=pd.read_csv(dest/'video_index.csv')
    assert len(video)==video.video.nunique()==162 and video.groupby('task').size().eq(9).all()
    for row in video.itertuples():
        assert sha(dest/row.video)==row.sha256
        assert (base/'sample'/(Path(row.video).stem+'.jpg')).is_file()
    comps=list((dest/'MP4/comparisons').glob('*.mp4'))
    assert len(comps)>=4
    for p in comps:
        sample=read(base/'sample'/(p.stem+'.json'))
        assert sha(p)==sample['sha256'] and (base/'sample'/(p.stem+'.jpg')).exists()
        for g,h in zip(sample['groups'],sample['source_actions']):
            assert h==video[(video.method==g)&(video.task==sample['task'])].iloc[0].action_sha256
    rec.update(video=len(video),comparison=len(comps),base_hash=sha(dest/'manifest.json'))
    print(rec,flush=True)
    (base/'validation.json').write_text(json.dumps(rec,indent=2))
    arc=ROOT/'archives/lidar_v22b.zip'
    files=[ROOT/'scripts/run_lidar_v22b.sh']
    for d in ['scripts/lidar_v22b','vlfm/lidar_b','test/lidar_b']:
        files.extend(p for p in (ROOT/d).glob('*') if p.suffix in ('.py','.sh'))
    for d in ['formal','counter','smoke2']:
        files.extend(p for p in (base/d).glob('*/*') if p.suffix in ('.json','.jsonl'))
    files.extend(p for p in dest.iterdir() if p.is_file())
    files.extend(p for p in base.glob('*.csv') if p.name not in ['memory_analysis.csv','metrics.csv','episodes.csv','video_index.csv','frontier_decisions.csv'])
    files.extend((base/'sample').glob('*.json'))
    for f in ['overhead.json','validation.json','verify.log','movie.log','matrix.log','tests.log','comparisons.log','history.log','branches.log']:
        files.append(base/f)
    # Save the exact Hydra files used for each task, independent of the analysis archive.
    with zipfile.ZipFile(arc,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(files):z.write(p,str(p.relative_to(ROOT)))
        for i,(p,a) in tasks().items():
            z.write(p/'hydra/.hydra/config.yaml',f'configs/{i}.yaml')
    with zipfile.ZipFile(arc) as z:assert z.testzip() is None
    print('verified',arc,arc.stat().st_size,sha(arc))
if __name__=='__main__':pack()
