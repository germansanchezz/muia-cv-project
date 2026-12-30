"""Faster R-CNN: ejecución CLI y notebooks. Solo checkpoints propios/de confianza."""
import argparse, csv, json, os, random, time, sys, platform, zipfile
from pathlib import Path
from contextlib import nullcontext
import numpy as np
import torch
import torchvision
from torch.utils.data import Dataset,DataLoader
import rasterio
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2,FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from protocol import NAMES,load_records,save_json,digest,evaluate,submission,ap_at_iou

BASE=Path(__file__).resolve().parent

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def read_image(root,r):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',rasterio.errors.NotGeoreferencedWarning)
        with rasterio.open(root/r['filename']) as src:
            if src.count!=3 or any(t!='uint8' for t in src.dtypes): raise ValueError(f"RGB uint8 requerido: {r['filename']}")
            if (src.width,src.height)!=(r['width'],r['height']): raise ValueError('TIFF y JSON difieren en tamaño')
            return src.read()

class XView(Dataset):
    def __init__(self,root,records,augment=False,seed=42,epoch=0):
        self.root=Path(root); self.records=records; self.augment=augment; self.seed=seed; self.epoch=epoch
    def __len__(self): return len(self.records)
    def __getitem__(self,index):
        r=self.records[index]; image=torch.from_numpy(read_image(self.root,r).copy()).float()/255.
        boxes=torch.tensor(r['boxes'],dtype=torch.float32).reshape(-1,4)
        labels=torch.tensor(r['labels'],dtype=torch.int64)
        # Augmentación independiente del orden/worker para poder reanudar por época.
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,self.epoch,index]))
        if self.augment:
            if rng.random()<.5:
                image=image.flip(-1); boxes[:,[0,2]]=r['width']-boxes[:,[2,0]]
            if rng.random()<.5:
                image=image.flip(-2); boxes[:,[1,3]]=r['height']-boxes[:,[3,1]]
        target=dict(boxes=boxes,labels=labels,image_id=torch.tensor(index),
            area=(boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1]),iscrowd=torch.zeros(len(boxes),dtype=torch.int64))
        return image,target

def collate(batch): return tuple(zip(*batch))
def worker_init(worker):
    torch.set_num_threads(1)

def loader(root,records,cfg,training=False,epoch=0):
    ds=XView(root,records,training,cfg['seed'],epoch)
    gen=torch.Generator().manual_seed(cfg['seed']+epoch)
    kw=dict(batch_size=cfg['batch_size'],shuffle=training,num_workers=cfg['workers'],
        collate_fn=collate,pin_memory=True,drop_last=False,generator=gen,worker_init_fn=worker_init)
    if cfg['workers']>0: kw.update(prefetch_factor=2)
    return DataLoader(ds,**kw)

def build_model(cfg,pretrained=True):
    model=fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1 if pretrained else None,
        weights_backbone=None,trainable_backbone_layers=3 if pretrained else None,
        min_size=cfg['size'],max_size=cfg['size'],box_score_thresh=cfg['score_threshold'],
        box_nms_thresh=cfg['nms_iou'],box_detections_per_img=cfg['detections_per_image'])
    model.roi_heads.box_predictor=FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features,5)
    # Misma política con/sin preentrenamiento: entrenar layer2..4 + FPN + RPN + ROI.
    for name,p in model.backbone.body.named_parameters():
        p.requires_grad=any(name.startswith(k) for k in ('layer2','layer3','layer4'))
    # Estadísticas y parámetros BN congelados: lotes pequeños, también en cabeza v2.
    for module in model.modules():
        if isinstance(module,torch.nn.modules.batchnorm._BatchNorm):
            module.eval()
            for p in module.parameters(): p.requires_grad=False
    return model

def train_mode(model):
    model.train()
    for module in model.modules():
        if isinstance(module,torch.nn.modules.batchnorm._BatchNorm): module.eval()

def sync(device):
    if device.type=='cuda': torch.cuda.synchronize()

def atomic_torch(path,obj):
    temp=path.with_suffix(path.suffix+'.tmp'); torch.save(obj,temp); temp.replace(path)

def plot_examples(root,records,out,predictions=None):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig,axes=plt.subplots(2,2,figsize=(12,12))
    for ax,r in zip(axes.flat,records[:4]):
        ax.imshow(np.moveaxis(read_image(root,r),0,-1)); ax.axis('off'); ax.set_title(r['filename'],fontsize=7)
        if predictions is None: things=[(b,c,1) for b,c in zip(r['boxes'],r['labels'])]
        else: things=[(p['box'],p['label'],p['score']) for p in predictions[r['filename']] if p['score']>=.25]
        for b,c,s in things:
            ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,edgecolor=f'C{c}',linewidth=.8))
            ax.text(b[0],b[1],f'{NAMES[c-1]} {s:.2f}',fontsize=5,color=f'C{c}')
    fig.tight_layout(); fig.savefig(out); plt.close(fig)

@torch.inference_mode()
def predict(model,dl,records,device):
    model.eval(); predictions={}; cursor=0; saturated=0
    start=time.perf_counter()
    for images,_ in dl:
        outputs=model([x.to(device,non_blocking=True) for x in images])
        for output in outputs:
            r=records[cursor]; cursor+=1
            boxes=output['boxes'].cpu().numpy(); scores=output['scores'].cpu().numpy(); labels=output['labels'].cpu().numpy()
            if not np.isfinite(boxes).all() or not np.isfinite(scores).all(): raise ValueError('Predicción no finita')
            saturated+=int(len(scores)>=model.roi_heads.detections_per_img)
            boxes[:,0::2]=np.clip(boxes[:,0::2],0,r['width']); boxes[:,1::2]=np.clip(boxes[:,1::2],0,r['height'])
            predictions[r['filename']]=[dict(box=b.tolist(),score=float(s),label=int(c))
                for b,s,c in zip(boxes,scores,labels) if b[2]>b[0] and b[3]>b[1] and 1<=c<=4]
    sync(device)
    if cursor!=len(records): raise RuntimeError('No se evaluaron todas las imágenes')
    return predictions,time.perf_counter()-start,saturated

def train_epoch(model,dl,optimizer,scaler,cfg,device,epoch):
    train_mode(model); optimizer.zero_grad(set_to_none=True); sync(device)
    start=time.perf_counter(); totals={}; nimages=0; wait=0.; mark=time.perf_counter()
    nsteps=len(dl); accum=cfg['accumulation']; base_lr=optimizer.param_groups[0]['lr']
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats()
    for step,(images,targets) in enumerate(dl):
        wait+=time.perf_counter()-mark
        if epoch==0 and step<min(cfg['warmup_steps'],nsteps):
            factor=.1+.9*(step+1)/min(cfg['warmup_steps'],nsteps)
            for group in optimizer.param_groups: group['lr']=base_lr*factor
        else:
            for group in optimizer.param_groups: group['lr']=base_lr
        images=[x.to(device,non_blocking=True) for x in images]
        targets=[{k:v.to(device,non_blocking=True) for k,v in t.items()} for t in targets]
        context=torch.autocast(device_type='cuda',dtype=torch.float16) if cfg['amp'] and device.type=='cuda' else nullcontext()
        with context:
            losses=model(images,targets); loss=sum(losses.values())
        if not torch.isfinite(loss): raise FloatingPointError(f'Pérdida no finita: {losses}')
        group_size=min(accum,nsteps-(step//accum)*accum)
        scaler.scale(loss/group_size).backward()
        if (step+1)%accum==0 or step+1==nsteps:
            scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['clipnorm'])
            scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
        b=len(images); nimages+=b
        for k,v in dict(loss=loss,**losses).items(): totals[k]=totals.get(k,0)+float(v.detach())*b
        if (step+1)%100==0 or step+1==nsteps:
            print(f'epoch={epoch+1} step={step+1}/{nsteps} loss={float(loss):.4f}',flush=True)
        mark=time.perf_counter()
    sync(device); seconds=time.perf_counter()-start
    for group in optimizer.param_groups: group['lr']=base_lr
    return dict(**{k:v/nimages for k,v in totals.items()},train_seconds=seconds,
        images_per_second=nimages/seconds,data_wait_seconds=wait,
        gpu_peak_gib=torch.cuda.max_memory_allocated()/1024**3 if device.type=='cuda' else 0)

def write_history(out,rows):
    save_json(out/'history.json',rows)
    if rows:
        with (out/'history.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def figures(out,rows,metrics):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if rows:
        fig,axes=plt.subplots(1,3,figsize=(14,4)); ep=[r['epoch'] for r in rows]
        for ax,key,title in zip(axes,['loss','map50','train_seconds'],['Pérdida train','AP50 validación','Segundos train/época']):
            ax.plot(ep,[r[key] for r in rows]);ax.set(xlabel='Época',ylabel=title)
        fig.tight_layout();fig.savefig(out/'training.pdf');plt.close(fig)
    fig,ax=plt.subplots()
    for name,r in metrics['classes'].items(): ax.plot(r['recall'],r['precision'],label=f"{name} AP={r['ap']}")
    ax.set(xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,1));ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'precision_recall.pdf');plt.close(fig)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True);p.add_argument('--data',default=os.environ.get('XVIEW_DETECTION_DIR'))
    p.add_argument('--mode',choices=['prepare','smoke','train','evaluate','export','all'],default='smoke')
    p.add_argument('--resume',action='store_true');p.add_argument('--workers',type=int);p.add_argument('--output')
    p.add_argument('--allow-cpu',action='store_true')
    args=p.parse_args();cfg=json.loads(Path(args.config).read_text())
    if args.workers is not None: cfg['workers']=args.workers
    if not args.data: p.error('Indica --data /ruta/xview_detection')
    root=Path(args.data).resolve(); out=Path(args.output).resolve() if args.output else BASE/cfg['run_name']
    if args.mode=='smoke':out=out.parent/(out.name+'_smoke')
    out.mkdir(parents=True,exist_ok=True)
    seed_all(cfg['seed']); torch.set_num_threads(1)
    records,tr,va,manifest,audit=load_records(root)
    identity=dict(config=cfg,split=digest(manifest),
        annotations_sha256=__import__('hashlib').sha256((root/'xview_det_train.json').read_bytes()).hexdigest())
    identity_hash=digest(identity)
    if (out/'config.json').exists():
        previous=json.loads((out/'config.json').read_text())
        if previous['identity_hash']!=identity_hash: raise ValueError('Config/split/datos cambiaron: usa carpeta nueva')
    else:save_json(out/'config.json',dict(**identity,identity_hash=identity_hash))
    save_json(out/'split.json',manifest);save_json(out/'annotation_audit.json',audit)
    train_records=[records[i] for i in tr];valid_records=[records[i] for i in va]
    print('Train/valid:',len(tr),len(va),'| auditoría:',audit,flush=True)
    if args.mode=='prepare':
        plot_examples(root,train_records,out/'annotations.pdf')
        build_model(cfg,True) # descargar pesos antes de entrar al nodo si no tiene internet
        print('Pesos preparados y figura de cajas guardada.',flush=True);return
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type!='cuda' and not args.allow_cpu: raise RuntimeError('Sin GPU: solicitar nodo GPU; no entrenar en login')
    save_json(out/'environment.json',dict(python=platform.python_version(),torch=torch.__version__,
        torchvision=torchvision.__version__,rasterio=rasterio.__version__,
        cuda=torch.version.cuda,gpu=torch.cuda.get_device_name() if device.type=='cuda' else 'CPU'))
    print('GPU:',torch.cuda.get_device_name() if device.type=='cuda' else 'CPU',flush=True)
    resume=args.resume and args.mode in ('train','all')
    if resume and not (out/'last.pt').is_file():raise FileNotFoundError('No hay last.pt para reanudar')
    training=args.mode in ('smoke','train','all')
    if training and not resume and ((out/'last.pt').exists() or (out/'best.pt').exists()):
        raise FileExistsError('Hay checkpoints: usa --resume o una carpeta nueva')
    model=build_model(cfg,pretrained=training and not resume).to(device)
    if args.mode=='smoke':
        train_records=train_records[:cfg['batch_size']*12];valid_records=valid_records[:32]
    optimizer=torch.optim.SGD([v for v in model.parameters() if v.requires_grad],lr=cfg['lr'],momentum=.9,weight_decay=cfg['weight_decay'])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=3)
    scaler=torch.amp.GradScaler('cuda',enabled=cfg['amp'] and device.type=='cuda')
    start_epoch=0; best=-1.;bad=0;rows=[]
    if resume:
        # Cargar solo checkpoints propios, no archivos de terceros.
        ck=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        if ck['identity_hash']!=identity_hash:raise ValueError('Checkpoint incompatible')
        model.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer'])
        for state in optimizer.state.values():
            for k,v in state.items():
                if torch.is_tensor(v):state[k]=v.to(device)
        scheduler.load_state_dict(ck['scheduler']);scaler.load_state_dict(ck['scaler'])
        start_epoch=ck['epoch']+1;best=ck['best'];bad=ck['bad'];rows=ck['rows']
        torch.set_rng_state(ck['rng'])
        if device.type=='cuda':torch.cuda.set_rng_state_all(ck['cuda_rng'])
    max_epochs=1 if args.mode=='smoke' else cfg['epochs']
    if training:
        for epoch in range(start_epoch,max_epochs):
            if bad>=cfg['early_patience']:break
            epoch_start=time.perf_counter();lr_used=optimizer.param_groups[0]['lr']
            info=train_epoch(model,loader(root,train_records,cfg,True,epoch),optimizer,scaler,cfg,device,epoch)
            pred,seconds,sat=predict(model,loader(root,valid_records,cfg),valid_records,device)
            a50=ap_at_iou(valid_records,pred,.5)
            m=dict(map50=a50['map'],map75=ap_at_iou(valid_records,pred,.75,False)['map'],classes=a50['classes'])
            if m['map50'] is None:raise ValueError('Validación sin GT')
            improved=m['map50']>best+1e-8
            if improved: best=m['map50'];bad=0
            else:bad+=1
            scheduler.step(m['map50'])
            row=dict(epoch=epoch+1,lr=lr_used,**info,map50=m['map50'],map75=m['map75'],
                     validation_seconds=seconds,saturated_images=sat,epoch_seconds=time.perf_counter()-epoch_start)
            rows.append(row)
            if improved:
                atomic_torch(out/'best.pt',dict(model=model.state_dict(),epoch=epoch+1,metric=best,identity_hash=identity_hash))
                save_json(out/'best_metrics.json',m)
            atomic_torch(out/'last.pt',dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),epoch=epoch,best=best,bad=bad,
                rows=rows,identity_hash=identity_hash,rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else []))
            write_history(out,rows)
            print(f"Epoch {epoch+1}/{max_epochs}: AP50={m['map50']:.4f}, best={best:.4f}, "
                  f"train={info['train_seconds']:.1f}s, valid={seconds:.1f}s, "
                  f"remaining_train_estimate={(max_epochs-epoch-1)*row['epoch_seconds']/3600:.2f}h",flush=True)
        if args.mode=='smoke':
            print('SMOKE terminado: métricas de subconjunto NO comparables. Revisar tiempo y VRAM.',flush=True);return
    if args.mode in ('evaluate','export','all'):
        ck=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
        if ck['identity_hash']!=identity_hash:raise ValueError('Best incompatible')
        model.load_state_dict(ck['model']);model.to(device)
        if args.mode in ('evaluate','all'):
            pred,seconds,sat=predict(model,loader(root,valid_records,cfg),valid_records,device)
            m=evaluate(valid_records,pred);m.update(best_epoch=ck['epoch'],split_hash=identity['split'],
                score_threshold=cfg['score_threshold'],detections_per_image=cfg['detections_per_image'],
                saturated_images=sat,validation_seconds=seconds)
            save_json(out/'metrics.json',m);save_json(out/'validation_predictions.json',pred)
            if not rows and (out/'history.json').exists(): rows=json.loads((out/'history.json').read_text())
            figures(out,rows,m);plot_examples(root,valid_records,out/'detections.pdf',pred)
            print('Best validación AP50:',m['map50'],flush=True)
        if args.mode in ('export','all'):
            files=sorted(p for p in (root/'xview_test').rglob('*') if p.is_file() and p.suffix.lower() in ('.tif','.tiff'))
            if not files:raise FileNotFoundError('No hay TIFF de test')
            test=[]
            for f in files:
                with rasterio.open(f) as src:w,h=src.width,src.height
                test.append(dict(filename=f.relative_to(root).as_posix(),width=w,height=h,boxes=[],labels=[]))
            pred,seconds,sat=predict(model,loader(root,test,cfg),test,device)
            save_json(out/'prediction.json',submission(test,pred))
            save_json(out/'test_info.json',dict(images=len(test),seconds=seconds,saturated_images=sat))
            with zipfile.ZipFile(out/'submission.zip','w',zipfile.ZIP_DEFLATED) as z:z.write(out/'prediction.json','prediction.json')
            print('Exportado:',out/'submission.zip',flush=True)

if __name__=='__main__':main()
