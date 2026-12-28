"""Screen novel HM3D validation floors by geometry alone, before model comparisons."""
from pathlib import Path
import numpy as np
import habitat_sim
from scipy.ndimage import label,distance_transform_edt
from scripts.audit.effective_memory_results import GROUP,DATA,save
OUT=GROUP/'scene_screen'


def measure(path):
    pf=habitat_sim.PathFinder()
    if not pf.load_nav_mesh(str(path)):return
    vertices=np.asarray(pf.build_navmesh_vertices())
    if not len(vertices):return
    heights=np.round(vertices[:,1]*2)/2
    values,counts=np.unique(heights,return_counts=True)
    best=None
    for h in values[counts.argsort()[-5:]]:
        valid=pf.get_topdown_view(.1,float(h),.45)
        ids,n=label(valid)
        if n==0:continue
        pixels=np.bincount(ids.ravel())[1:]
        index=pixels.argmax()+1
        area=pixels.max()*.01
        if best and area<=best['area']:continue
        core=distance_transform_edt(ids==index)>.55/.1
        cores,_=label(core)
        sizes=np.bincount(cores.ravel())[1:]*.01
        best=dict(scene=path.parent.name,height=float(h),area=area,wide_cores=int(sum(sizes>=2)))
    return best


if __name__=='__main__':
    paths=sorted(Path('data/scene_datasets/hm3d/val').glob('*/*.basis.navmesh'))
    used={Path(d['scene_id']).parent.name for d in DATA}
    rows=[]
    for p in paths:
        r=measure(p)
        if r:
            r.update(development=r['scene'] in used,
                     eligible=r['area']>=100 and r['wide_cores']>=4 and r['scene'] not in used)
            rows.append(r)
    save(OUT/'episodes.csv',rows)
    picks=sorted([r for r in rows if r['eligible']],key=lambda r:(-r['wide_cores'],-r['area'],r['scene']))
    save(OUT/'summary.json',dict(meshes=len(paths),measured=len(rows),eligible=len(picks),pilot=picks[:8]))
    save(OUT/'manifest.json',dict(rule='Exclude six dev scenes; largest connected slice among five most common half-metre NavMesh heights. At least 100 m² and four separated clearance cores >0.55m, >=2m². Sort by cores and area. Proxies only. No outcome data.'))
    print(len(paths),len(picks),picks[:2])
