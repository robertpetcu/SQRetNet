"""Validation-only audit of the four follow-up capacity/encoding runs and matched historical references."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from . import audit_final as af
from .objectives import probabilities
from .train import load_fold, scores

LARGE = Path('outputs/stage2/training_large')
REFS = ('C_large40_vqc', 'C_large40_trig', 'C_large40_focalrps_vqc')
PAIRS = [('C_large40_full_vqc','C_large40_full_trig'),
         ('C_large40_linear_vqc','C_large40_linear_trig'),
         ('C_large40_full_vqc','C_large40_vqc'),
         ('C_large40_full_trig','C_large40_trig'),
         ('C_large40_linear_vqc','C_large40_vqc'),
         ('C_large40_linear_trig','C_large40_trig')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--workers', type=int, default=10)
    p.add_argument('--resamples', type=int, default=10000)
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=False)
    df=pd.read_csv(af.ROOT/'labels.csv')
    digest=hashlib.sha256(af.SPLITS.read_bytes()).hexdigest()
    names=[r['id'] for r in csv.DictReader(open('cluster/large_followup.tsv'),delimiter='\t')]
    records={};summary=[];missing=[];errors=[];comparisons=list(PAIRS)
    for run in [LARGE/n for n in names]+[LARGE/n for n in REFS]:
        if not (run/'metrics.json').exists(): missing.append(run.name);continue
        c=json.loads((run/'config.json').read_text());m=json.loads((run/'metrics.json').read_text())
        assert c['fold']==0 and not c['pilot'] and m['checkpoint']=='final_ema' and c['split_sha256']==digest
        tr,va,labels=load_fold(af.ROOT,af.SPLITS,0)
        with np.load(run/'predictions.npz',allow_pickle=False) as z: data={k:z[k] for k in z.files}
        y,h,o=data['labels'],data['predictions'],data['ordinal_scores']
        assert np.array_equal(data['indices'],va) and np.array_equal(y,df.label.to_numpy()[va])
        group=df.group.to_numpy()[va]; prior=np.bincount(labels,minlength=5)/len(labels)
        probs=probabilities(torch.from_numpy(data['outputs']),c['loss']).numpy()
        dest=a.output/run.name;dest.mkdir()
        cal,details=af.crossfit(y,group,probs,h,o,prior,c['class_weighting'])
        modes={'native':h,'map':probs.argmax(1),'calibrated_crossfit':cal}
        result={mode:scores(y,pred,o) for mode,pred in modes.items()}
        result['calibration_rules']=details
        if run.name in names:
            af.TTA_PRESETS.add(c['experiment'])
            try:
                result.update(af.gpu_eval(run,c,data,a,dest))
                with np.load(dest/'gpu_predictions.npz',allow_pickle=False) as z:
                    for mode in ('no_global','no_regional','constant_regional','tta4','tta8'):
                        if mode in z:modes[mode]=z[mode].copy()
            except Exception as exc:
                errors.append({'run':run.name,'error':str(exc)});print('GPU audit error',run.name,repr(exc),flush=True)
                if torch.cuda.is_available():torch.cuda.empty_cache()
        for mode, pred in modes.items():
            key=run.name if mode=='native' else run.name+':'+mode
            records[key]=(y,group,pred)
            if mode!='native' and run.name in names:
                comparisons.append((run.name,key) if mode in ('no_global','no_regional','constant_regional') else (key,run.name))
        np.savez_compressed(dest/'decoders.npz',indices=va,labels=y,probabilities=probs,**modes)
        (dest/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        for mode, metrics in result.items():
            if isinstance(metrics,dict) and 'qwk' in metrics:
                summary.append(dict(run=run.name,mode=mode,**{k:metrics[k] for k in ('qwk','macro_f1','accuracy','auc_0_vs_1')}))
        print(run.name,result['native'],flush=True)
    pd.DataFrame(summary).to_csv(a.output/'summary.csv',index=False)
    rows=[]
    if records:
        names2=list(records); y,group,_=records[names2[0]]
        _,g=np.unique(group,return_inverse=True);ng=int(g.max()+1)
        mats=[]
        for yy,gg,pred in records.values():
            assert np.array_equal(yy,y) and np.array_equal(gg,group)
            mats.append(np.bincount(g*25+y*5+pred,minlength=ng*25).reshape(ng,25))
        mat=np.concatenate(mats,axis=1).astype(np.float32)
        rng=np.random.default_rng(2026);samples=[]
        for start in range(0,a.resamples,128):
            b=min(128,a.resamples-start);ix=rng.integers(0,ng,(b,ng))
            cnt=np.bincount((ix+np.arange(b)[:,None]*ng).ravel(),minlength=b*ng).reshape(b,ng).astype(np.float32)
            samples.append(af.cm_metrics((cnt@mat).reshape(b,len(names2),5,5)))
        samples=np.concatenate(samples);lookup={n:i for i,n in enumerate(names2)}
        for x,z in comparisons:
            if x not in records or z not in records:continue
            delta=af.hard_metrics(y,records[x][2])-af.hard_metrics(y,records[z][2]); boot=samples[:,lookup[x]]-samples[:,lookup[z]]
            for i,metric in enumerate(('qwk','macro_f1','accuracy')):
                lo,hi=np.quantile(boot[:,i],[.025,.975]);rows.append(dict(model=x,control=z,metric=metric,delta=delta[i],ci_low=lo,ci_high=hi))
    pd.DataFrame(rows,columns=['model','control','metric','delta','ci_low','ci_high']).to_csv(a.output/'contrasts.csv',index=False)
    (a.output/'status.json').write_text(json.dumps(dict(completed_large=sum(n in records for n in names),missing=missing,gpu_errors=errors,resamples=a.resamples,split_sha256=digest),indent=2))

if __name__=='__main__':main()
