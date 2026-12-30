"""Protocolo compartible con one-stage. Sin dependencias PyTorch."""
import json
from pathlib import Path
import hashlib
import numpy as np
from sklearn.model_selection import train_test_split

NAMES = ['Small car', 'Bus', 'Truck', 'Building']

def save_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))
    temp.replace(path)

def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()

def values(x): return list(x.values()) if isinstance(x, dict) else x

def load_records(data_dir):
    root = Path(data_dir).resolve()
    raw = json.loads((root/'xview_det_train.json').read_text())
    images = values(raw['images']); annotations = values(raw['annotations'])
    by_id = {str(x['image_id']): [] for x in images}
    if len(by_id) != len(images): raise ValueError('image_id repetidos')
    for ann in annotations:
        key = str(ann['image_id'])
        if key not in by_id: raise ValueError(f'Anotación sin imagen: {key}')
        by_id[key].append(ann)
    records, audit = [], dict(total_boxes=0, clipped=0, zero_area=0, outside=0)
    for im in images:
        name = im['filename']; full = (root/name).resolve()
        if not full.is_relative_to(root): raise ValueError('Ruta fuera del dataset')
        if not full.is_file(): raise FileNotFoundError(full)
        w,h = int(im['width']),int(im['height'])
        if min(w,h) <= 0: raise ValueError('Dimensiones inválidas')
        boxes, labels = [], []
        for ann in by_id[str(im['image_id'])]:
            audit['total_boxes'] += 1
            cls = ann['category_id']
            if cls not in NAMES: raise ValueError(f'Clase inesperada {cls}: se esperan nombres del formato docente')
            b = np.asarray(ann['bbox'],dtype=float)
            if b.shape != (4,) or not np.isfinite(b).all(): raise ValueError('Caja no finita/mal formada')
            if b[2] < b[0] or b[3] < b[1]: raise ValueError(f'Caja invertida; revisar formato xyxy: {name} {b}')
            if b[2] == b[0] or b[3] == b[1]: audit['zero_area'] += 1; continue
            clipped = np.clip(b, [0,0,0,0], [w,h,w,h])
            if not np.array_equal(b,clipped): audit['clipped'] += 1
            if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]: audit['outside'] += 1; continue
            boxes.append(clipped.tolist()); labels.append(NAMES.index(cls)+1) # 0 es fondo
        records.append(dict(filename=name,width=w,height=h,boxes=boxes,labels=labels))
    if len(set(r['filename'] for r in records)) != len(records): raise ValueError('Archivos repetidos')
    train,valid = train_test_split(np.arange(len(records)),test_size=.1,random_state=1,shuffle=True)
    manifest = dict(random_state=1,train=[records[i]['filename'] for i in train],
                    valid=[records[i]['filename'] for i in valid],classes=NAMES)
    return records,train.tolist(),valid.tolist(),manifest,audit

def ious(box, boxes):
    boxes=np.asarray(boxes,float).reshape(-1,4); b=np.asarray(box,float)
    inter=np.maximum(np.minimum(boxes[:,2:],b[2:])-np.maximum(boxes[:,:2],b[:2]),0).prod(1)
    union=np.maximum(boxes[:,2:]-boxes[:,:2],0).prod(1)+np.maximum(b[2:]-b[:2],0).prod()-inter
    return inter/np.maximum(union,np.finfo(float).eps)

def ap_at_iou(records, predictions, threshold=.5, curves=True):
    per_class={}
    for cls,name in enumerate(NAMES,1):
        gt={r['filename']:np.asarray([b for b,c in zip(r['boxes'],r['labels']) if c==cls]).reshape(-1,4) for r in records}
        matched={key:np.zeros(len(b),bool) for key,b in gt.items()}
        support=sum(len(b) for b in gt.values())
        dets=[(p['score'],key,p['box']) for key in gt for p in predictions.get(key,[]) if p['label']==cls]
        dets.sort(key=lambda x:-x[0]); tp=[]
        for _,key,box in dets:
            ov=ious(box,gt[key]); j=int(ov.argmax()) if len(ov) else -1
            hit=j>=0 and ov[j]>=threshold and not matched[key][j]
            tp.append(int(hit))
            if hit: matched[key][j]=True
        cum=np.cumsum(tp,dtype=float); rec=cum/max(support,1); prec=cum/np.arange(1,len(tp)+1)
        mr=np.r_[0,rec,1]; mp=np.maximum.accumulate(np.r_[0,prec,0][::-1])[::-1]
        ix=np.where(mr[1:]!=mr[:-1])[0]
        ap=float(np.sum((mr[ix+1]-mr[ix])*mp[ix+1])) if support else None
        row=dict(ap=ap,support=support,detections=len(tp),tp=int(sum(tp)),fp=len(tp)-sum(tp),fn=support-sum(tp))
        if curves: row.update(recall=rec.tolist(),precision=prec.tolist())
        per_class[name]=row
    aps=[x['ap'] for x in per_class.values() if x['ap'] is not None]
    return dict(map=float(np.mean(aps)) if aps else None,classes=per_class)

def evaluate(records,predictions):
    base=ap_at_iou(records,predictions,.5)
    multi={f'{v:.2f}':ap_at_iou(records,predictions,float(v),False)['map'] for v in np.arange(.5,.96,.05)}
    return dict(map50=base['map'],map75=multi['0.75'],
        mean_voc_ap_50_95=float(np.mean([x for x in multi.values() if x is not None])),
        ap_by_iou=multi,classes=base['classes'],
        protocol='VOC all-points; xyxy continuous; IoU >= threshold; NOT official COCO AP; GT absent classes excluded')

def submission(records,predictions):
    out=dict(images={},annotations={},categories=dict(enumerate(NAMES))); idx=0
    if len({Path(r['filename']).name for r in records})!=len(records): raise ValueError('Basenames de test repetidos')
    for i,r in enumerate(records):
        anns=[]; image_id=Path(r['filename']).name
        for p in predictions.get(r['filename'],[]):
            b=np.clip(p['box'],[0,0,0,0],[r['width'],r['height'],r['width'],r['height']]).astype(int).tolist()
            if b[2]<=b[0] or b[3]<=b[1]: continue
            if not 1<=p['label']<=4: raise ValueError('Etiqueta no válida')
            anns.append(dict(image_id=image_id,category_id=NAMES[p['label']-1],bbox=b,confidence=str(p['score'])))
        out['images'][str(i)]=dict(image_id=image_id,filename=r['filename'],width=r['width'],height=r['height'],num_objects=len(anns))
        for a in anns: out['annotations'][str(idx)]=a; idx+=1
    assert sum(r['num_objects'] for r in out['images'].values())==len(out['annotations'])
    return out
