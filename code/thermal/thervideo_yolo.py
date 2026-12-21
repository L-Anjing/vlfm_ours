#!/usr/bin/env python3
"""Paired LLVIP static-frame TherVideo -> YOLO26 experiment (two environments).
Run generate in the configured TherVideo env; run detect in the YOLO env.
No VLFM core changes. 33 repeated frames per independent still image, not a motion test.
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
W, H, N = 640, 512, 33


def index(folder, suffixes):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    found = {}
    for p in sorted(folder.rglob('*')):
        if p.is_file() and p.suffix.lower() in suffixes:
            if p.stem in found:
                raise ValueError(f'Duplicate stem {p.stem}: {found[p.stem]} / {p}')
            found[p.stem] = p.resolve()
    return found


def crop_bounds(w, h):
    # Same geometry as official thervideo/video.py: to_model_frame.
    if w * 4 > h * 5:
        nw = int(round(h * 5 / 4))
        return (w - nw) // 2, 0, nw, h
    nh = int(round(w * 4 / 5))
    return 0, (h - nh) // 2, w, nh


def align(img):
    import cv2
    h, w = img.shape[:2]
    x, y, cw, ch = crop_bounds(w, h)
    return cv2.resize(img[y:y+ch, x:x+cw], (W, H), interpolation=cv2.INTER_AREA)


def read_img(path, mode):
    import cv2
    img = cv2.imread(str(path), mode)
    if img is None:
        raise ValueError(f'Cannot decode image: {path}')
    return img


def save_img(path, img):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img):
        raise OSError(f'Cannot write {path}')


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def load_gt(path, w, h, cls):
    if path is None:
        return None
    x, y, cw, ch = crop_bounds(w, h)
    out = []
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f'Expected YOLO detection label (class xc yc w h): {path}: {line}')
        c, xc, yc, bw, bh = map(float, fields)
        if c != cls:
            continue
        if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
            raise ValueError(f'Invalid normalized box: {path}: {line}')
        a = max(0., ((xc-bw/2)*w-x)*W/cw)
        b = max(0., ((yc-bh/2)*h-y)*H/ch)
        d = min(float(W), ((xc+bw/2)*w-x)*W/cw)
        e = min(float(H), ((yc+bh/2)*h-y)*H/ch)
        if d > a and e > b:
            out.append([a, b, d, e])
    return out


def generate(a):
    import cv2
    import numpy as np
    out = a.output.resolve()
    manifest = out / 'manifest.json'
    if manifest.exists():
        raise FileExistsError(f'{manifest} exists. Use a new --output directory (avoid mixing runs).')
    rgb = index(a.rgb, EXT)
    ir = index(a.thermal, EXT)
    labels = index(a.labels, {'.txt'}) if a.labels.is_dir() else {}
    common = sorted(rgb.keys() & ir.keys())
    print(f'RGB={len(rgb)}, real thermal={len(ir)}, matched={len(common)}, matched labels={sum(k in labels for k in common)}', flush=True)
    if not common:
        raise ValueError('No matching RGB and thermal stems. Check --rgb and --thermal.')
    if a.limit < 1:
        raise ValueError('--limit must be positive')
    chosen = sorted(random.Random(a.seed).sample(common, min(a.limit, len(common))))
    repo = a.ther_repo.resolve()
    if not (repo / 'thervideo').is_dir():
        raise FileNotFoundError(f'TherVideo repository not found: {repo}')
    wan = (a.wan_dir or repo/'checkpoints/Wan2.2-TI2V-5B-Diffusers').resolve()
    ckpt = (a.ther_checkpoint or repo/'checkpoints/thervideo_offline.safetensors').resolve()
    if not wan.is_dir() or not ckpt.is_file():
        raise FileNotFoundError(f'Check --wan-dir / --ther-checkpoint: {wan}, {ckpt}')
    sys.path.insert(0, str(repo))
    from thervideo import TherVideoPipeline
    from thervideo.video import write_video
    out.mkdir(parents=True, exist_ok=True)
    # Check all source pairs before loading expensive model.
    records = []
    for k in chosen:
        r = read_img(rgb[k], cv2.IMREAD_COLOR)
        t = read_img(ir[k], cv2.IMREAD_GRAYSCALE)
        if r.shape[:2] != t.shape[:2]:
            raise ValueError(f'Pair {k} has different RGB/thermal sizes: {r.shape}, {t.shape}. Verify registration before proceeding.')
        h, w = t.shape
        gt = load_gt(labels.get(k), w, h, a.gt_class)
        records.append({'id': k, 'rgb_source': str(rgb[k]), 'thermal_source': str(ir[k]),
                        'label_source': str(labels[k]) if k in labels else None,
                        'source_size_wh': [w,h], 'crop_xywh': list(crop_bounds(w,h)), 'gt_xyxy': gt})
    print(f'Selected: {chosen}; loading TherVideo once', flush=True)
    pipe = TherVideoPipeline.from_pretrained(str(wan), str(ckpt), device=a.ther_device)
    for i, rec in enumerate(records, 1):
        k = rec['id']
        print(f'[{i}/{len(records)}] {k}', flush=True)
        r = align(read_img(rgb[k], cv2.IMREAD_COLOR))
        t = align(read_img(ir[k], cv2.IMREAD_GRAYSCALE))
        frames = np.repeat(cv2.cvtColor(r, cv2.COLOR_BGR2RGB)[None], N, axis=0)
        thermal = np.asarray(pipe(frames, sensor=a.sensor, steps=a.steps, guidance=a.guidance, seed=a.seed))
        if thermal.shape != (N,H,W) or thermal.dtype != np.uint8:
            raise ValueError(f'Unexpected TherVideo output: {thermal.shape}, {thermal.dtype}')
        # Fixed midpoint, no cherry-picking based on detection results.
        save_img(out/'rgb'/f'{k}.png', r)
        save_img(out/'thermal_real'/f'{k}.png', t)
        save_img(out/'thermal_generated'/f'{k}.png', thermal[N//2])
        (out/'videos').mkdir(exist_ok=True)
        write_video(str(out/'videos'/f'{k}_rgb.mp4'), frames)
        write_video(str(out/'videos'/f'{k}_thermal.mp4'), thermal)
    write_json(manifest, {'mode':'static repeated RGB frames, independent clips', 'frames_per_clip':N,
                          'selected_frame_zero_based':N//2, 'size_wh':[W,H], 'seed':a.seed,
                          'sensor':a.sensor, 'steps':a.steps, 'guidance':a.guidance,
                          'ther_checkpoint':str(ckpt), 'wan_dir':str(wan), 'gt_class':a.gt_class,
                          'records':records})
    print(f'Generation complete: {manifest}', flush=True)


def generate_video(a):
    import cv2
    import numpy as np

    src, out = a.video_source.resolve(), a.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output not empty: {out}')

    meta = json.loads((src/'metadata.json').read_text())
    paths = sorted((src/'rgb_frames').glob('*.png'))

    if len(paths) < N or len(paths) != meta['frames'] or meta['fps'] != 10:
        raise ValueError('Expected complete >=33 frame sequence at 10 FPS')

    raw = [read_img(p, cv2.IMREAD_COLOR) for p in paths]
    h,w = raw[0].shape[:2]

    if any(im.shape != raw[0].shape for im in raw):
        raise ValueError('Inconsistent frame dimensions')

    frames = np.stack([
        cv2.cvtColor(align(im), cv2.COLOR_BGR2RGB)
        for im in raw
    ])

    repo = a.ther_repo.resolve()
    wan = (a.wan_dir or repo/'checkpoints/Wan2.2-TI2V-5B-Diffusers').resolve()
    ckpt = (a.ther_checkpoint or repo/'checkpoints/thervideo_offline.safetensors').resolve()

    if not (repo/'thervideo').is_dir() or not wan.is_dir() or not ckpt.is_file():
        raise FileNotFoundError(f'Check TherVideo paths: {repo}, {wan}, {ckpt}')

    sys.path.insert(0, str(repo))
    from thervideo import TherVideoPipeline
    from thervideo.video import write_video

    pipe = TherVideoPipeline.from_pretrained(
        str(wan), str(ckpt), device=a.ther_device
    )

    thermal = np.asarray(pipe(
        frames, sensor=a.sensor, steps=a.steps,
        guidance=a.guidance, seed=a.seed
    ))

    if thermal.shape != (len(frames), H, W) or thermal.dtype != np.uint8:
        raise ValueError(f'Unexpected thermal output: {thermal.shape}, {thermal.dtype}')

    records = []
    ref_box = None
    ref = src/'depth_change_mask.png'

    if ref.is_file() and (src/'after_rgb.png').is_file() and np.array_equal(raw[0], read_img(src/'after_rgb.png', cv2.IMREAD_COLOR)):
        mask = read_img(ref, cv2.IMREAD_GRAYSCALE)

        if mask.shape != (h,w):
            raise ValueError('Reference mask size mismatch')

        x,y,cw,ch = crop_bounds(w,h)
        mask = cv2.resize(
            mask[y:y+ch,x:x+cw], (W,H),
            interpolation=cv2.INTER_NEAREST
        )

        ys,xs = np.where(mask > 0)

        if len(xs):
            ref_box = [[
                int(xs.min()), int(ys.min()),
                int(xs.max()+1), int(ys.max()+1)
            ]]
            save_img(out/'reference'/f'{paths[0].stem}.png', mask)

    for i,p in enumerate(paths):
        k = p.stem
        save_img(out/'rgb'/f'{k}.png',
                 cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR))
        save_img(out/'thermal_generated'/f'{k}.png', thermal[i])

        records.append({
            'id':k,
            'gt_xyxy':ref_box if i==0 else None,
            'rgb_source':str(p)
        })

    (out/'videos').mkdir(exist_ok=True)
    write_video(str(out/'videos/rgb.mp4'), frames)
    write_video(str(out/'videos/thermal.mp4'), thermal)

    write_json(out/'manifest.json', {
        'mode':'Habitat RGB video',
        'groups':['generated'],
        'size_wh':[W,H],
        'frames':len(frames),
        'fps':10,
        'sensor':a.sensor,
        'steps':a.steps,
        'guidance':a.guidance,
        'seed':a.seed,
        'source':str(src),
        'camera_motion':meta.get('camera_motion'),
        'wan_dir':str(wan),
        'ther_checkpoint':str(ckpt),
        'reference_note':'First frame depth-change proxy only if exact RGB match; not semantic GT.',
        'records':records
    })

    print(f'Generation complete: {out}', flush=True)


def iou(a,b):
    x = max(0., min(a[2],b[2])-max(a[0],b[0]))
    y = max(0., min(a[3],b[3])-max(a[1],b[1]))
    inter = x*y
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union > 0 else 0.


def match(dets, gt, threshold):
    if gt is None:
        return None
    free = set(range(len(gt)))
    pairs = []
    for d in sorted(dets, key=lambda z:z['conf'], reverse=True):
        if not free:
            break
        j = max(sorted(free), key=lambda n:iou(d['xyxy'],gt[n]))
        score = iou(d['xyxy'],gt[j])
        if score >= threshold:
            free.remove(j)
            b, g = d['xyxy'],gt[j]
            err = (((b[0]+b[2]-g[0]-g[2])/2)**2+((b[1]+b[3]-g[1]-g[3])/2)**2)**.5
            pairs.append((score,err))
    return {'tp':len(pairs),'fp':len(dets)-len(pairs),'fn':len(gt)-len(pairs),
            'ious':[p[0] for p in pairs], 'center_errors_px':[p[1] for p in pairs]}


def mean(x):
    return sum(x)/len(x) if x else None


def detect(a):
    import cv2
    import numpy as np
    out = a.output.resolve()
    man = json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    groups = tuple(man.get('groups', ['real','generated']))
    if not a.weights.is_file():
        raise FileNotFoundError(a.weights)
    target = out/'detection'
    if target.exists():
        raise FileExistsError(f'{target} already exists; move it aside to rerun detection.')
    if a.backend == "yolov7":
        import torch
        from vlfm.vlm.yolov7 import YOLOv7

        if torch.cuda.is_available():
            torch.cuda.set_device(int(a.device))

        model = YOLOv7(
            weights=str(a.weights.resolve()),
            image_size=a.imgsz
        )
        names = {0: "person"}
        cls = 0
    else:
        from ultralytics import YOLO

        model = YOLO(str(a.weights.resolve()))
        if model.task != "detect":
            raise ValueError("Expected detection model")

        names = model.names
        if isinstance(names, list):
            names = dict(enumerate(names))

        cls = a.person_class
        if cls is None:
            ids = [
                int(k) for k,v in names.items()
                if str(v).lower() in {
                    "person", "human", "pedestrian", "people"
                }
            ]
            if len(ids) != 1:
                raise ValueError("Specify --person-class")
            cls = ids[0]

        if cls not in names:
            raise ValueError(f"Invalid person class: {cls}")
    target.mkdir(parents=True)
    print(f'YOLO class {cls}={names[cls]}, imgsz={a.imgsz}, conf={a.conf}', flush=True)
    rows, detail = [], []
    totals = {k:{'tp':0,'fp':0,'fn':0,'ious':[],'center_errors_px':[], 'count':0,'conf':[], 'labeled_images':0} for k in groups}
    for rec in man['records']:
        k = rec['id']
        gt = rec['gt_xyxy']
        rgb = read_img(out/'rgb'/f'{k}.png',cv2.IMREAD_COLOR)
        panels = []
        rgb_gt = rgb.copy()
        if gt is not None:
            for b in gt:
                cv2.rectangle(rgb_gt, tuple(map(int,b[:2])),tuple(map(int,b[2:])),(0,255,0),2)
        panels.append(('RGB / GT' if gt is not None else 'RGB (no GT)',rgb_gt))
        item = {'id':k,'gt_xyxy':gt}
        row = {'id':k,'gt_count':len(gt) if gt is not None else None}
        for group in groups:
            img = read_img(out/f'thermal_{group}'/f'{k}.png',cv2.IMREAD_GRAYSCALE)
            bgr = cv2.cvtColor(img,cv2.COLOR_GRAY2BGR)
            if a.backend == "yolov7":
                rgb_input = cv2.cvtColor(
                    bgr, cv2.COLOR_BGR2RGB
                )

                result = model.predict(
                    rgb_input,
                    conf_thres=a.conf,
                    iou_thres=a.nms_iou
                )
                result.filter_by_class(["person"])
                result.filter_by_conf(a.conf)

                h, w = bgr.shape[:2]
                scale = np.array([w,h,w,h])
                dets = []
                plotted = bgr.copy()

                for box, score in zip(
                    result.boxes.detach().cpu().numpy(),
                    result.logits.detach().cpu().numpy()
                ):
                    xyxy = np.clip(box * scale, 0, scale)
                    x1,y1,x2,y2 = xyxy

                    if x2 <= x1 or y2 <= y1:
                        continue

                    dets.append({
                        "xyxy": xyxy.tolist(),
                        "conf": float(score)
                    })

                    cv2.rectangle(
                        plotted,
                        (int(x1),int(y1)),
                        (int(x2),int(y2)),
                        (0,255,0),2
                    )
                    cv2.putText(
                        plotted,
                        f"person {score:.2f}",
                        (int(x1),max(15,int(y1)-5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        .5,(0,255,0),1
                    )
            else:
                res = model.predict(
                    bgr, imgsz=a.imgsz, conf=a.conf,
                    iou=a.nms_iou, classes=[cls],
                    device=a.device, verbose=False
                )[0]
                boxes = res.boxes
                dets = [] if boxes is None else [
                    {"xyxy":b,"conf":float(c)}
                    for b,c in zip(
                        boxes.xyxy.cpu().tolist(),
                        boxes.conf.cpu().tolist()
                    )
                ]
                plotted = res.plot()
            save_img(target/group/f'{k}.png',plotted)
            panels.append((f'{group.upper()} thermal',bgr))
            panels.append((f'{group.upper()} YOLO',plotted))
            m = match(dets,gt,a.match_iou)
            item[group] = {'detections':dets,'gt_match':m}
            row[f'{group}_count'] = len(dets)
            row[f'{group}_mean_conf'] = mean([d['conf'] for d in dets])
            t = totals[group]
            t['count'] += len(dets)
            t['conf'].extend(d['conf'] for d in dets)
            if m is not None:
                t['labeled_images'] += 1
                for f in ('tp','fp','fn'):
                    t[f] += m[f]; row[f'{group}_{f}'] = m[f]
                t['ious'].extend(m['ious']); t['center_errors_px'].extend(m['center_errors_px'])
                row[f'{group}_mean_gt_iou'] = mean(m['ious'])
                row[f'{group}_mean_center_error_px'] = mean(m['center_errors_px'])
            else:
                for f in ('tp','fp','fn','mean_gt_iou','mean_center_error_px'):
                    row[f'{group}_{f}'] = None
        strips = []
        for title,img in panels:
            strip = np.full((H+32,W,3),245,np.uint8); strip[32:] = img
            cv2.putText(strip,title,(10,23),cv2.FONT_HERSHEY_SIMPLEX,.65,(20,20,20),1,cv2.LINE_AA)
            strips.append(strip)
        save_img(target/'comparisons'/f'{k}.png',np.hstack(strips))
        rows.append(row); detail.append(item)
        print(k, {g: row[f'{g}_count'] for g in groups}, flush=True)
    with (target/'per_image.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = {}
    for group,t in totals.items():
        tp,fp,fn = t['tp'],t['fp'],t['fn']
        summary[group] = {'total_detections':t['count'],'mean_detection_conf':mean(t['conf']),
                          'labeled_images':t['labeled_images'], 'tp':tp if t['labeled_images'] else None,
                          'fp':fp if t['labeled_images'] else None, 'fn':fn if t['labeled_images'] else None,
                          'precision':tp/(tp+fp) if tp+fp else None, 'recall':tp/(tp+fn) if tp+fn else None,
                          'mean_matched_gt_iou':mean(t['ious']), 'mean_matched_center_error_px':mean(t['center_errors_px'])}
    write_json(target/'detections.json', detail)
    write_json(target/'summary.json',{'weights':str(a.weights.resolve()),'backend':a.backend,'model_class':cls,'class_name':names[cls],
        'imgsz':a.imgsz,'confidence_threshold':a.conf,'nms_iou_requested':a.nms_iou,'gt_match_iou':a.match_iou,
        'note':man.get('reference_note','Fixed confidence, midpoint only; GT metrics use labeled pairs only. Not mAP or motion validation.'),
        'images':len(rows),'groups':summary})
    print(json.dumps(summary,indent=2)); print(f'Results: {target}',flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest='mode',required=True)
    g = sp.add_parser('generate',help='Run in TherVideo environment')
    g.add_argument('--video-source', type=Path)
    g.add_argument('--rgb',type=Path,default=ROOT/'data/LLVIP/visible/test')
    g.add_argument('--thermal',type=Path,default=ROOT/'data/thermal_test/images')
    g.add_argument('--labels',type=Path,default=ROOT/'data/thermal_test/labels')
    g.add_argument('--output',type=Path,default=ROOT/'outputs/thermal_generation_test')
    g.add_argument('--ther-repo',type=Path,required=True)
    g.add_argument('--wan-dir',type=Path)
    g.add_argument('--ther-checkpoint',type=Path)
    g.add_argument('--ther-device',default='cuda')
    g.add_argument('--sensor',choices=['radiometric','agc8'],default='agc8')
    g.add_argument('--steps',type=int,default=30)
    g.add_argument('--guidance',type=float,default=2.)
    g.add_argument('--seed',type=int,default=100)
    g.add_argument('--limit',type=int,default=5)
    g.add_argument('--gt-class',type=int,default=0)
    d = sp.add_parser('detect',help='Run in YOLO26 environment')
    d.add_argument('--output',type=Path,default=ROOT/'outputs/thermal_generation_test')
    d.add_argument('--backend', choices=['yolo26','yolov7'], default='yolo26')
    d.add_argument('--weights',type=Path,default=ROOT/'weights/yolo26/yolo26m/best.pt')
    d.add_argument('--imgsz',type=int,default=960)
    d.add_argument('--conf',type=float,default=.25)
    d.add_argument('--nms-iou',type=float,default=.5)
    d.add_argument('--match-iou',type=float,default=.5)
    d.add_argument('--device',default='0')
    d.add_argument('--person-class',type=int)
    a = p.parse_args()
    if a.mode == 'generate':
        (generate_video if a.video_source else generate)(a)
    else:
        detect(a)


if __name__ == '__main__':
    main()
