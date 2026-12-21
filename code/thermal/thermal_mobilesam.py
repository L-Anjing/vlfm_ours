#!/usr/bin/env python3
"""Test VLFM-style MobileSAM on 8-bit thermal images with YOLO GT boxes."""
import argparse
import csv
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from mobile_sam import SamPredictor, sam_model_registry

ROOT = Path(__file__).resolve().parents[2]


def read_boxes(path, w, h, class_id):
    boxes = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f'Expected YOLO detection labels (5 columns): {path}')
        c, x, y, bw, bh = map(float, fields)
        if int(c) != class_id:
            continue
        b = np.array([(x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h], dtype=np.float32)
        b[[0, 2]] = b[[0, 2]].clip(0, w-1)
        b[[1, 3]] = b[[1, 3]].clip(0, h-1)
        if b[2] > b[0] and b[3] > b[1]:
            boxes.append(b)
    return boxes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--images', type=Path, required=True)
    ap.add_argument('--labels', type=Path, required=True)
    ap.add_argument('--weights', type=Path, default=ROOT/'weights/mobile_sam/mobile_sam.pt')
    ap.add_argument('--output', type=Path, default=ROOT/'outputs/thermal_mobilesam')
    ap.add_argument('--limit', type=int, default=30)
    ap.add_argument('--seed', type=int, default=100)
    ap.add_argument('--class-id', type=int, default=0)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    for p in (a.images, a.labels, a.weights):
        if not p.exists():
            ap.error(f'Not found: {p}')
    if a.limit < 1:
        ap.error('--limit must be positive')
    candidates = []
    for p in sorted(a.images.rglob('*')):
        if not p.is_file() or p.suffix.lower() not in ('.png','.jpg','.jpeg','.bmp','.tif','.tiff'):
            continue
        rel = p.relative_to(a.images)
        lab = a.labels / rel.with_suffix('.txt')
        if lab.is_file() and any(line.split() and float(line.split()[0]) == a.class_id for line in lab.read_text(encoding='utf-8').splitlines()):
            candidates.append((p, lab, rel))
    if not candidates:
        ap.error('No matching labeled images; check directories and --class-id')
    random.Random(a.seed).shuffle(candidates)
    a.output.mkdir(parents=True, exist_ok=True)
    model = sam_model_registry['vit_t'](checkpoint=str(a.weights)).to(a.device).eval()
    predictor = SamPredictor(model)
    def sync():
        if torch.device(a.device).type == 'cuda':
            torch.cuda.synchronize(a.device)
    fields = ['image','instance','x1','y1','x2','y2','sam_predicted_iou','mask_pixels','outside_box_fraction','encoder_ms','decoder_ms']
    with (a.output/'results.csv').open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for i,(p,lab,rel) in enumerate(candidates[:a.limit],1):
            gray = cv2.imread(str(p),cv2.IMREAD_UNCHANGED)
            if gray is None:
                raise RuntimeError(f'Cannot read {p}')
            if gray.dtype != np.uint8:
                raise ValueError(f'{p}: use 8-bit thermal imagery; do not silently rescale radiometric data')
            if gray.ndim == 3:
                gray = cv2.cvtColor(gray,cv2.COLOR_BGRA2GRAY if gray.shape[2]==4 else cv2.COLOR_BGR2GRAY)
            h,w = gray.shape
            rgb = cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
            boxes = read_boxes(lab,w,h,a.class_id)
            if not boxes:
                continue
            raw = cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
            boxed, overlay = raw.copy(),raw.copy()
            combined = np.zeros((h,w),bool)
            mask_dir = a.output/'masks'/rel.parent/p.name
            mask_dir.mkdir(parents=True,exist_ok=True)
            sync(); t=time.perf_counter()
            with torch.inference_mode():
                predictor.set_image(rgb)
            sync(); enc_ms=(time.perf_counter()-t)*1000
            for j,b in enumerate(boxes):
                sync(); t=time.perf_counter()
                with torch.inference_mode():
                    masks,scores,_ = predictor.predict(box=b,multimask_output=False)
                sync(); dec_ms=(time.perf_counter()-t)*1000
                mask=masks[0].astype(bool)
                combined |= mask
                x1,y1,x2,y2=np.rint(b).astype(int)
                cv2.rectangle(boxed,(x1,y1),(x2,y2),(0,180,255),2)
                inside=np.count_nonzero(mask[y1:y2+1,x1:x2+1]); total=int(mask.sum())
                cv2.imwrite(str(mask_dir/f'{j:03d}.png'),mask.astype(np.uint8)*255)
                writer.writerow(dict(zip(fields,[str(rel),j,*b.tolist(),float(scores[0]),total,(total-inside)/total if total else '',enc_ms,dec_ms])))
            overlay[combined]=(0.45*overlay[combined]+0.55*np.array([0,255,0])).astype(np.uint8)
            contours,_=cv2.findContours(combined.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay,contours,-1,(0,255,0),1)
            mask_view=cv2.cvtColor(combined.astype(np.uint8)*255,cv2.COLOR_GRAY2BGR)
            panels=[]
            for name,img in [('Thermal',raw),('GT box',boxed),('MobileSAM',overlay),('Mask',mask_view)]:
                panel=cv2.copyMakeBorder(img,30,0,0,0,cv2.BORDER_CONSTANT,value=(30,30,30))
                cv2.putText(panel,name,(8,21),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),1,cv2.LINE_AA)
                panels.append(panel)
            out=a.output/'visualizations'/rel.parent/(p.name+'.png');out.parent.mkdir(parents=True,exist_ok=True)
            if not cv2.imwrite(str(out),np.hstack(panels)):
                raise RuntimeError(f'Cannot save {out}')
            print(f'[{i}/{min(len(candidates),a.limit)}] {rel}: {len(boxes)} person(s)')
            f.flush()
    print(f'Done: {a.output.resolve()}')

if __name__=='__main__':
    main()
