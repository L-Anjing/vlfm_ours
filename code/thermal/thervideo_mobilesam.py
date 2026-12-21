#!/usr/bin/env python3
"""Compare MobileSAM on real/generated LLVIP thermal, using saved YOLO pixel XYXY boxes.
Run in existing vlfm environment. Does not rerun YOLO/TherVideo or change their outputs.
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GROUPS = ('real', 'generated')


def save_image(path, image):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f'Cannot write {path}')


def read_image(path):
    import cv2
    import numpy as np
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint8:
        raise ValueError(f'Expected readable 8-bit image: {path}')
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    raise ValueError(f'Unexpected image shape: {path}: {image.shape}')


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def panel(img, title):
    import cv2
    p = cv2.copyMakeBorder(img, 34, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30,30,30))
    cv2.putText(p, title, (9,23), cv2.FONT_HERSHEY_SIMPLEX, .57, (240,240,240), 1, cv2.LINE_AA)
    return p


def run(a):
    import cv2
    import numpy as np
    import torch
    from mobile_sam import SamPredictor, sam_model_registry

    base = a.input.resolve()
    out = (a.output or base/'segmentation').resolve()
    if out.exists():
        raise FileExistsError(f'{out} already exists; use --output to choose a new run directory.')
    if not a.weights.is_file():
        raise FileNotFoundError(a.weights)
    if a.limit is not None and a.limit < 1:
        raise ValueError('--limit must be positive')
    manifest = json.loads((base/'manifest.json').read_text(encoding='utf-8'))
    groups = tuple(manifest.get('groups', GROUPS))
    source = base/'detection/detections.json'
    details = json.loads(source.read_text(encoding='utf-8'))
    ids = [str(r['id']) for r in manifest['records']]
    records = {str(r['id']): r for r in details}
    if len(ids) != len(set(ids)) or len(records) != len(details) or set(ids) != set(records):
        raise ValueError('Manifest and detections must contain the same unique sample IDs.')
    if a.limit is not None:
        ids = ids[:a.limit]
    if not ids:
        raise ValueError('No samples in manifest')
    w, h = manifest['size_wh']
    # Validate all inputs before creating outputs; pixel XYXY is already in aligned image coordinates.
    jobs = []
    for k in ids:
        if not k or Path(k).name != k or k in {'.','..'}:
            raise ValueError(f'Unsafe sample ID: {k!r}')
        for group in groups:
            path = base/f'thermal_{group}'/f'{k}.png'
            img = read_image(path)
            if img.shape[:2] != (h,w):
                raise ValueError(f'Image/manifest size mismatch: {path}: {img.shape}')
            dets = []
            for d in records[k][group]['detections']:
                box = np.asarray(d['xyxy'], dtype=np.float32)
                conf = float(d['conf'])
                if box.shape != (4,) or not np.isfinite(box).all() or not math.isfinite(conf) or not 0 <= conf <= 1:
                    raise ValueError(f'Invalid detection: {k} {group}: {d}')
                # Ultralytics uses continuous image-edge coordinates [0,W], [0,H].
                box[[0,2]] = box[[0,2]].clip(0,w)
                box[[1,3]] = box[[1,3]].clip(0,h)
                if box[2] <= box[0] or box[3] <= box[1]:
                    raise ValueError(f'Degenerate box: {k} {group}: {d}')
                dets.append((box,conf))
            jobs.append((k,group,path,dets))

    device = torch.device(a.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; check vlfm environment or use --device cpu.')
    model = sam_model_registry['vit_t'](checkpoint=str(a.weights.resolve())).to(device).eval()
    predictor = SamPredictor(model)
    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    out.mkdir(parents=True)
    instances, images = [], []
    panels = {}
    for n,(k,group,path,dets) in enumerate(jobs,1):
        raw = read_image(path)
        rgb = cv2.cvtColor(raw,cv2.COLOR_BGR2RGB)
        boxed, overlay = raw.copy(), raw.copy()
        combined = np.zeros((h,w),dtype=bool)
        enc_ms = None
        local = []
        if dets:
            sync(); t = time.perf_counter()
            with torch.inference_mode():
                predictor.set_image(rgb)
            sync(); enc_ms = (time.perf_counter()-t)*1000
        colors = [(0,255,0),(255,150,0),(180,0,255),(0,180,255),(255,255,0)]
        for j,(box,conf) in enumerate(dets):
            sync(); t = time.perf_counter()
            with torch.inference_mode():
                masks, scores, _ = predictor.predict(box=box,multimask_output=False)
            sync(); dec_ms = (time.perf_counter()-t)*1000
            mask = np.asarray(masks[0],dtype=bool)
            score = float(scores[0])
            if mask.shape != (h,w) or not math.isfinite(score):
                raise ValueError(f'Unexpected mask/score: {k} {group} {j}')
            x1,y1 = np.floor(box[:2]).astype(int)
            x2,y2 = np.ceil(box[2:]).astype(int)
            x1,x2 = max(0,x1), min(w,x2)
            y1,y2 = max(0,y1), min(h,y2)
            total = int(mask.sum()); inside = int(mask[y1:y2,x1:x2].sum())
            combined |= mask
            color = colors[j % len(colors)]
            overlay[mask] = (overlay[mask].astype(np.float32)*.45 + np.array(color)*.55).astype(np.uint8)
            contours,_ = cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay,contours,-1,color,1)
            cv2.rectangle(boxed,(x1,y1),(x2-1,y2-1),color,2)
            cv2.putText(boxed,f'{j}: {conf:.2f}',(x1,max(14,y1-4)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
            save_image(out/group/'masks'/k/f'{j:03d}.png',mask.astype(np.uint8)*255)
            row = dict(id=k,group=group,instance=j,det_conf=conf,x1=float(box[0]),y1=float(box[1]),x2=float(box[2]),y2=float(box[3]),sam_predicted_iou=score,mask_pixels=total,mask_fraction=total/(w*h),outside_box_fraction=(total-inside)/total if total else None,decoder_ms=dec_ms)
            local.append(row); instances.append(row)
        mask_img = combined.astype(np.uint8)*255
        save_image(out/group/'combined_masks'/f'{k}.png',mask_img)
        save_image(out/group/'overlays'/f'{k}.png',overlay)
        save_image(out/group/'boxes'/f'{k}.png',boxed)
        mask_view = cv2.cvtColor(mask_img,cv2.COLOR_GRAY2BGR)
        title = 'REAL' if group=='real' else 'GENERATED'
        strip = np.hstack([panel(raw,f'{title} thermal'),panel(boxed,f'YOLO boxes: {len(dets)}'),panel(overlay,f'MobileSAM: {sum(r["mask_pixels"]>0 for r in local)}/{len(dets)} nonempty'),panel(mask_view,'Combined mask')])
        panels[group] = strip
        if group == groups[-1]:
            save_image(out/'comparisons'/f'{k}.png',np.vstack([panels[g] for g in groups]))
            panels.clear()
        images.append(dict(id=k,group=group,detections=len(dets),nonempty_masks=sum(r['mask_pixels']>0 for r in local),combined_mask_pixels=int(combined.sum()),mean_sam_predicted_iou=mean([r['sam_predicted_iou'] for r in local]),mean_outside_box_fraction=mean([r['outside_box_fraction'] for r in local]),encoder_ms=enc_ms,mean_decoder_ms=mean([r['decoder_ms'] for r in local])))
        print(f'[{n}/{len(jobs)}] {k} {group}: {len(dets)} boxes, {images[-1]["nonempty_masks"]} nonempty masks',flush=True)
    fields = ['id','group','instance','det_conf','x1','y1','x2','y2','sam_predicted_iou','mask_pixels','mask_fraction','outside_box_fraction','decoder_ms']
    write_csv(out/'per_instance.csv',instances,fields)
    write_csv(out/'per_image.csv',images,list(images[0]))
    summary = {}
    for group in groups:
        im = [r for r in images if r['group']==group]
        ins = [r for r in instances if r['group']==group]
        nonempty = sum(r['nonempty_masks'] for r in im)
        summary[group] = dict(images=len(im),images_without_detections=sum(r['detections']==0 for r in im),detections=len(ins),nonempty_masks=nonempty,nonempty_mask_rate=nonempty/len(ins) if ins else None,mean_sam_predicted_iou=mean([r['sam_predicted_iou'] for r in ins]),mean_outside_box_fraction=mean([r['outside_box_fraction'] for r in ins]),mean_encoder_ms=mean([r['encoder_ms'] for r in im]),mean_decoder_ms=mean([r['decoder_ms'] for r in ins]))
    result = dict(input=str(base),detections_json=str(source),weights=str(a.weights.resolve()),device=str(device),size_wh=[w,h],groups=summary,note='SAM predicted IoU is model confidence, not measured GT mask IoU. Nonempty masks and box leakage are diagnostic only. No detected box means no segmentation attempted. Two groups use their own YOLO boxes; differences may reflect detection as well as segmentation.')
    if groups == ('generated',):
        refs = []
        for k in ids:
            rp = base/'reference'/f'{k}.png'
            if rp.is_file():
                ref = cv2.imread(str(rp), cv2.IMREAD_GRAYSCALE)>0
                pred = cv2.imread(str(out/'generated/combined_masks'/f'{k}.png'), cv2.IMREAD_GRAYSCALE)>0
                if ref.shape != pred.shape:
                    raise ValueError('Reference/predicted mask shape mismatch')
                union = int((ref|pred).sum())
                refs.append({
                    'id':k,
                    'depth_proxy_mask_iou':int((ref&pred).sum())/union if union else None
                })
        result['depth_proxy_comparison'] = refs
        result['note'] = 'Depth proxy is not semantic mask GT; SAM predicted IoU is model confidence.'
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,indent=2,allow_nan=False)); print(f'Results: {out}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'outputs/thermal_generation_test')
    p.add_argument('--weights',type=Path,default=ROOT/'weights/mobile_sam/mobile_sam.pt')
    p.add_argument('--output',type=Path,help='Default: INPUT/segmentation; must not exist')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--limit',type=int,help='Default: all samples in the previous experiment')
    run(p.parse_args())

if __name__ == '__main__':
    main()
