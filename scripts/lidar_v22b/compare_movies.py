"""Step-locked comparison from the individually checked source videos."""
from movie import *
def compare(i,gs,name):
    records=[read(episode(i,g)/'video.json') for g in gs]
    assert all(v['bounds']==records[0]['bounds'] for v in records)
    readers=[ff.read_frames(str(dest/v['video']),pix_fmt='bgr24',input_params=['-threads','2'],output_params=['-threads','1']) for v in records]
    for r in readers:assert next(r)['fps']==8
    target=root/'comparisons'/f'{name}.mp4'
    n=max(z['steps'] for z in records)
    enc=encode(target,(1920,1080))
    buf=np.full((1080,1920,3),dark,'B')
    for t in range(n):
        for j,(r,rec) in enumerate(zip(readers,records)):
            u=(j%2)*960;v=(j//2)*540
            cell=buf[v:v+540,u:u+960]
            if t<rec['steps']:
                a=np.frombuffer(next(r),'B').reshape(H,W,3)
                cell[:]=cv2.resize(a,(960,540),interpolation=cv2.INTER_AREA)
            elif t==rec['steps']:
                cv2.rectangle(cell,(150,239),(810,301),dark,-1)
                label(cell,'TERMINATED AT STEP '+str(t),270,280,1.0,gold,2)
            if len(gs)==3:
                buf[540:,960:]=dark
                label(buf,'GEOMETRY   /   TASK '+str(i),1040,650,.90,white,2)
                label(buf,'Same start    /    Action '+str(t+1)+' of 500',1040,710,.77,muted)
                label(buf,'B    Semantic baseline',1040,792,.74)
                label(buf,'I     Geometry only',1040,850,.74)
                label(buf,'H    Geometry + accumulated memory',1040,908,.74)
        enc.send(buf)
    for r in readers:assert next(r,None) is None
    enc.close()
    digest=check(target,n,(1920,1080))
    print('SYNC',i,gs,name,n,digest,flush=True)
    (base/'sample'/f'{name}.json').write_text(json.dumps(dict(task=i,groups=gs,steps=n,sha256=digest,
        source_actions=[x['action_sha256'] for x in records])))
if __name__=='__main__':
    if len(sys.argv)>1:compare(int(sys.argv[1]),*sys.argv[2:])
    else:
        for name,gs in [('lidar','BCDE'),('memory','BFGH'),('full','ABEH'),('geometry','BIH')]:
            compare(3,gs,'comparison_'+name)
