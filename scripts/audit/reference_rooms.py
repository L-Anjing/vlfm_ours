"""OFFLINE ONLY. HM3D annotated floor texture sampled on reachable NavMesh components."""
import csv,json,struct,gzip
from pathlib import Path
import numpy as np,cv2
from scipy.spatial import cKDTree
from scipy.ndimage import label
from scipy.spatial.transform import Rotation
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from functools import lru_cache
from collections import Counter
ROOT=Path('results/active')
CACHE=Path('runtime/cache/effective_memory')
BASE=ROOT/'expected_area_reobs_uniform'
DATA=list(csv.DictReader(open(BASE/'episodes.csv')))
FIXTURE=json.load(gzip.open('results/fixtures/hm3d_24.json.gz'))['episodes']
GT=json.load(open(ROOT/'gt_instances_cache.json'))
cv2.setNumThreads(1)


def episode(i):
    row=DATA[i]
    ep=next(e for e in FIXTURE if Path(e['scene_id']).name==Path(row['scene_id']).name and str(e['episode_id'])==row['episode_id'])
    return ep,GT[Path(row['scene_id']).name+'::'+row['episode_id']]


@lru_cache(maxsize=1)
def floor_points(base):
    table=list(csv.reader(open(base+'.semantic.txt')))[1:]
    rooms={int(k):int(r) for k,_,_,r in table}
    lookup={int(c,16):int(r) for _,c,cat,r in table if cat.strip().lower() in ('floor','rug','carpet')}
    with open(base+'.semantic.glb','rb') as f:
        f.seek(12)
        size,_=struct.unpack('<II',f.read(8))
        m=json.loads(f.read(size))
        buf=memoryview(f.read())[8:]
    def view(key):
        v=m['bufferViews'][key]
        start=v.get('byteOffset',0)
        return buf[start:start+v['byteLength']]
    def attrib(key,n):
        a=m['accessors'][key]
        assert a['componentType']==5126
        return np.frombuffer(view(a['bufferView']),'<f4',n*a['count'],a.get('byteOffset',0)).reshape(-1,n)
    @lru_cache(maxsize=4)
    def tex(mat):
        idx=m['materials'][mat]['pbrMetallicRoughness']['baseColorTexture']['index']
        im=m['images'][m['textures'][idx]['source']]
        return cv2.imdecode(np.frombuffer(view(im['bufferView']),np.uint8),1)
    coords=[]
    for mesh in m['meshes']:
        for p in mesh['primitives']:
            attr=p['attributes']
            if 'TEXCOORD_0' not in attr:continue
            xyz=attrib(attr['POSITION'],3)
            uv=attrib(attr['TEXCOORD_0'],2)
            image=tex(p['material'])
            h,w=image.shape[:2]
            x,y=np.clip(uv*[w,h],0,[w-1,h-1]).astype(int).T
            b,g,r=image[y,x].astype('int32').T
            rgb=r*65536+g*256+b
            colors,inv=np.unique(rgb,return_inverse=True)
            ids=np.array([lookup.get(c,-1) for c in colors])[inv]
            ok=ids>=0
            coords.append(np.c_[xyz[ok,0],-xyz[ok,1],xyz[ok,2],ids[ok]])
    return np.vstack(coords),rooms


def xy(world,ep):
    return -Rotation.from_quat(ep['start_rotation']).inv().apply(world-np.array(ep['start_position']))[:,[2,0]]


def build(i):
    import habitat_sim
    ep,gt=episode(i)
    base=DATA[i]['scene_id'][:-10]
    samples,rooms=floor_points(base)
    origin=np.asarray(ep['start_position'])
    floor=samples[np.abs(samples[:,2]-origin[1])<.35]
    assert len(floor)>20,(i,len(floor))
    pf=habitat_sim.PathFinder()
    assert pf.load_nav_mesh(base+'.basis.navmesh')
    lower=np.array(pf.get_bounds()[0])
    walk=pf.get_topdown_view(.1,float(origin[1]),.45).astype(bool)
    cc,_=label(walk)
    rr,cl=np.where(walk)
    xz=np.c_[cl,rr]*.1+lower[[0,2]]
    idx=cKDTree(xz).query(origin[[0,2]])[1]
    walk=cc==cc[rr[idx],cl[idx]]
    rr,cl=np.where(walk)
    xz=np.c_[cl,rr]*.1+lower[[0,2]]
    points=xy(np.c_[xz[:,0],np.full(len(rr),origin[1]),xz[:,1]],ep)
    dist,inds=cKDTree(floor[:,:2]).query(xz,k=5)
    from scipy.stats import mode
    seed=mode(floor[inds,3].astype(int),axis=1,keepdims=False).mode
    source=np.where(dist[:,0]<.38)[0]
    assert len(source)>0
    ids=np.full(walk.shape,-1)
    ids[walk]=np.arange(len(rr))
    edges=[]
    for dy,dx in [(0,1),(1,0)]:
        a=ids[:-1,:] if dy else ids[:,:-1]
        b=ids[1:,:] if dy else ids[:,1:]
        valid=(a>=0)&(b>=0)
        edges.append(np.array([a[valid],b[valid]]))
    src,dst=np.hstack(edges)
    graph=csr_matrix((np.ones(len(src)),(src,dst)),shape=(len(rr),len(rr)))
    lengths,_,sources=dijkstra(graph,indices=source,directed=False,min_only=True,return_predecessors=True)
    region=seed[sources].copy()
    region[lengths>20]=-1
    # Reject isolated texture islands smaller than 0.5 square metres.
    raster=np.full(walk.shape,-1)
    raster[walk]=region
    for r in np.unique(region[region>=0]):
        parts,num=label(raster==r)
        for k,count in enumerate(np.bincount(parts.ravel())[1:],1):
            if count<50:raster[parts==k]=-1
    region=raster[walk]
    portals=[]
    for a,b in set(tuple(sorted(pair)) for pair in zip(region[src],region[dst]) if min(pair)>=0 and pair[0]!=pair[1]):
        sel=((region[src]==a)&(region[dst]==b))|((region[src]==b)&(region[dst]==a))
        seam=np.zeros_like(walk)
        seam[rr[src[sel]],cl[src[sel]]]=True
        parts,num=label(seam,np.ones((3,3)))
        for k in range(1,num+1):
            chosen=sel&(parts[rr[src],cl[src]]==k)
            if chosen.sum()<2:continue
            mid=(points[src[chosen]]+points[dst[chosen]])/2
            center=mid[np.linalg.norm(mid-mid.mean(0),axis=1).argmin()]
            portals.append([a,b,*center,np.ptp(mid,axis=0).max()+.1])
    goal_rooms=np.array([rooms.get(g['object_id'],-1) for g in gt],int)
    means=np.mean(region>=0)
    print(i,base.split('/')[-1],len(floor),len(points),round(len(source)/len(region),2),round(means,2),
          sorted(Counter(region).items()),len(portals),goal_rooms,flush=True)
    np.savez_compressed(CACHE/f'ref_{i:02}.npz',points=points,regions=region,goals=goal_rooms,
                        portals=np.asarray(portals).reshape(-1,5),floor_support=len(source)/len(region))


if __name__=='__main__':
    for i in range(24):build(i)
