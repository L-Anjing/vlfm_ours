"""CPU batch within the pinned, network-isolated ThermalNav image. No ROS nodes."""
import io,base64,sys, os, time, signal, random, contextlib, traceback
from pathlib import Path
from multiprocessing import Pool
import cv2
import numpy as np
sys.path.insert(0,os.environ['ROSE2_SOURCE_ROOT']+'/src')
from rose_v1_repo.fft_structure_extraction import FFTStructureExtraction
from rose_v2_repo import minibatch,parameters
cv2.setNumThreads(1)


def segment(occ):
    # Mirror /rose_tools/segment.py, including unknown padding and upstream defaults.
    y,x=np.where(occ>=0)
    start=np.maximum(0,[x.min()-5,y.min()-5])
    roi=occ[start[1]:y.max()+6,start[0]:x.max()+6]
    side=2*((max(roi.shape)+1)//2)
    image=np.full((side,side),200,np.uint8)
    image[:roi.shape[0],:roi.shape[1]]=np.where(roi==0,255,np.where(roi==100,0,200))
    random.seed(0)
    np.random.seed(0)
    rose=FFTStructureExtraction(image,peak_height=.2,par=50)
    rose.process_map()
    rose.simple_filter_map(.18)
    rose.generate_initial_hypothesis_simple()
    rose.find_walls_flood_filing()
    params=parameters.ParameterObj()
    params.comp=list(rose.main_directions)
    model=minibatch.Minibatch()
    model.start_main(parameters,params,rose.analysed_map.astype(np.uint8),image,None,False)
    labels=np.zeros_like(occ,np.int32)
    for idx,room in enumerate(model.rooms_th1 or [],1):
        for poly,value in [(room.exterior,idx)]+[(h,0) for h in room.interiors]:
            cv2.fillPoly(labels,[np.rint(np.asarray(poly.coords)+start).astype(np.int32)],value)
    labels[occ!=0]=0
    return labels.astype('int16')


def run(file):
    i=int(file.stem[-2:])
    result=Path('/inputs/rose')/f'rose_{i:02d}.npz'
    if result.exists():return
    maps=np.load(file)['maps']
    history=[]
    def timeout(*_):raise TimeoutError()
    signal.signal(signal.SIGALRM,timeout)
    for t in range(0,len(maps),5 if i in (0,7,16) else 10):
        occ=maps[t]
        if history and np.array_equal(maps[history[-1][0]],occ):continue
        if (occ==100).sum()<3 or (occ==0).sum()<12:continue
        begin=time.monotonic()
        error=''
        try:
            signal.alarm(20)
            with open(os.devnull,'w') as stream,contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):
                labels=segment(occ)
            if not labels.any():error='empty'
        except Exception as exc:
            labels=np.zeros_like(occ,np.int16)
            error=str(type(exc).__name__)+str(exc)[:100]
        finally:signal.alarm(0)
        history.append((t,labels,time.monotonic()-begin,error))
    if history:
        ts,labels,latencies,errors=zip(*history)
        stream=io.BytesIO()
        np.savez_compressed(stream,t=ts,labels=labels,seconds=latencies,errors=errors)
        print(i,len(ts),sum(not e for e in errors),round(sum(latencies),2),set(errors),flush=True,file=sys.stderr)
        return i,base64.b64encode(stream.getvalue()).decode()


with Pool(4) as pool:
    for item in pool.imap_unordered(run,sorted(Path('/inputs').glob('maps_*.npz')),chunksize=1):
        if item:print("ROSE_CACHE",*item,flush=True)
