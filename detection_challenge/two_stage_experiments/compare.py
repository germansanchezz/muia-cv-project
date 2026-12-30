"""Comparar resultados finales; conservar mismo split y dataset."""
from pathlib import Path
import argparse,json,csv
from protocol import save_json

def main():
    p=argparse.ArgumentParser();p.add_argument('runs',nargs='+');p.add_argument('--output',default='comparison');args=p.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    rows=[];signature=None
    for run in map(Path,args.runs):
        c=json.loads((run/'config.json').read_text());m=json.loads((run/'metrics.json').read_text())
        sig=(c['split'],c['annotations_sha256'],c['config']['score_threshold'],c['config']['nms_iou'],c['config']['detections_per_image'])
        if signature is not None and sig!=signature:raise ValueError('No coinciden datos/split/umbrales de evaluación')
        signature=sig
        h=json.loads((run/'history.json').read_text())
        rows.append(dict(run=str(run.resolve()),size=c['config']['size'],best_epoch=m['best_epoch'],
            map50=m['map50'],map75=m['map75'],mean_voc_ap_50_95=m['mean_voc_ap_50_95'],
            train_hours=sum(r['train_seconds'] for r in h)/3600,
            train_validation_hours=sum(r['epoch_seconds'] for r in h)/3600,
            **{name+'_ap50':v['ap'] for name,v in m['classes'].items()}))
    rows.sort(key=lambda r:r['map50'],reverse=True)
    save_json(out/'comparison.json',rows)
    with (out/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    winner=rows[0]['run'];save_json(out/'selected.json',dict(run=winner,criterion='max validation VOC AP50',tie='first supplied run'))
    print('Seleccionado por validación:',winner)
    for r in rows:print(r)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots();ax.bar([Path(r['run']).name for r in rows],[r['map50'] for r in rows]);ax.set(ylabel='VOC AP50 validación',ylim=(0,1));fig.tight_layout();fig.savefig(out/'comparison.pdf')
if __name__=='__main__':main()
