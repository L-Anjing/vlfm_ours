"""Evaluate an independent scene classifier locally on frozen frames. No target labels."""
import numpy as np,torch,torchvision,time
from pathlib import Path
from PIL import Image
root=Path('/media/user/data1/carl/workspace/objectnav/ascent')
cache=Path('runtime/cache/effective_memory')
torch.set_num_threads(3)
net=torchvision.models.resnet50(weights=None,num_classes=365)
state=torch.load(root/'pretrained_weights/resnet50_places365.pth.tar',map_location='cpu',weights_only=True)
net.load_state_dict({k.removeprefix('module.'):v for k,v in state['state_dict'].items()})
net.eval()
transforms=torchvision.transforms
transform=transforms.Compose([transforms.Resize((256,256)),transforms.CenterCrop(224),transforms.ToTensor(),
    transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
with torch.inference_mode():
    for i in range(24):
        dest=cache/f'places_{i:02}.npz'
        if dest.exists():continue
        scores,latency=[],[]
        for a in range(0,500,16):
            batch=[]
            for t in range(a,min(500,a+16)):
                with np.load(f'runtime/cache/semantic_offline_eval/episode_{i:02}/frames/{t:03}.npz') as obs:
                    batch.append(transform(Image.fromarray(obs['rgb'])))
            x=torch.stack(batch)
            begin=time.monotonic()
            scores.append(net(x).softmax(-1).numpy())
            latency.append((time.monotonic()-begin)/len(batch))
        np.savez_compressed(dest,scores=np.concatenate(scores),latency=latency)
        print('Places365',i,len(np.concatenate(scores)),np.median(latency),flush=True)
