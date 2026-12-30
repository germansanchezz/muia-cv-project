"""Reevaluar prediction.json de VALIDACIÓN exportado por el compañero, nunca test sin GT."""
import argparse,json
from pathlib import Path
from protocol import load_records,NAMES,evaluate,save_json
p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--predictions',required=True);p.add_argument('--output',required=True)
a=p.parse_args();records,tr,va,manifest,audit=load_records(a.data);valid=[records[i] for i in va]
raw=json.loads(Path(a.predictions).read_text());images=list(raw['images'].values());anns=list(raw['annotations'].values())
by_id={str(im['image_id']):im['filename'] for im in images}
if len(by_id)!=len(images):raise ValueError('image_id repetidos')
if set(by_id.values())!={r['filename'] for r in valid}:raise ValueError('Se requiere exactamente el conjunto de VALIDACIÓN, incluidas imágenes sin detecciones')
pred={name:[] for name in by_id.values()}
for ann in anns:
    name=by_id[str(ann['image_id'])]
    pred[name].append(dict(box=ann['bbox'],label=NAMES.index(ann['category_id'])+1,score=float(ann['confidence'])))
# Cajas deben estar en píxeles originales xyxy y los umbrales/NMS deben documentarse.
metrics=evaluate(valid,pred);metrics['source']=str(Path(a.predictions));metrics['annotation_audit']=audit
save_json(Path(a.output),metrics);print('VOC AP50:',metrics['map50'])
