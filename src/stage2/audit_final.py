"""Final validation-only audit. No test access, no checkpoint selection/training."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import precision_recall_fscore_support
from .model_experimental import ExperimentalHRNet
from .objectives import probabilities, predict

ROOT = Path('sl2026-retina-set-c')
SPLITS = Path('outputs/stage2/cv_splits.npz')
FINAL = Path('outputs/stage2/training_final')
MODERN = Path('outputs/stage2/training_modern')
REFS = ('C_n30_multiattreg05_vqc', 'C_n30_multiattreg05_trig', 'C_n30_linpool_vqc',
        'C_n30_auxdecay_vqc', 'C_aux25_trig', 'C_global20')
TTA_PRESETS = {'n30_multiattreg05_vqc','n30_multiattreg05_trig','final_ce_vqc','final_ce_trig',
               'final_rps_vqc','final_rps_trig','final_dino_vqc','final_dino_trig'}


def cm_metrics(cm: np.ndarray) -> np.ndarray:
    """Vectorized QWK/F1/accuracy, confusion axes true,predicted."""
    cm = np.asarray(cm, dtype=np.float64)
    n = cm.sum(axis=(-2,-1))
    row, col = cm.sum(-1), cm.sum(-2)
    diag = np.diagonal(cm, axis1=-2, axis2=-1)
    cost = (np.arange(5)[:,None]-np.arange(5)[None,:])**2
    obs = (cm*cost).sum(axis=(-2,-1))
    exp = ((row[..., :,None]*col[...,None,:])*cost).sum(axis=(-2,-1))/np.maximum(n,1)
    qwk = np.where(exp>0, 1-obs/np.maximum(exp,1e-12), 0)
    f1 = (2*diag/np.maximum(row+col,1e-12)).mean(-1)
    acc = diag.sum(-1)/np.maximum(n,1)
    return np.stack((qwk,f1,acc),axis=-1)


def hard_metrics(y,p):
    return cm_metrics(np.bincount(y*5+p,minlength=25).reshape(5,5))


def utility(y,p):
    return float(hard_metrics(y,p) @ np.array([.4,.4,.2]))


def crossfit(y, group, probs, hard, ordinal, train_prior, weighting):
    """Fit decoder on other groups inside outer validation; never report in-sample fitted scores."""
    result = np.empty_like(y)
    details=[]
    prior = np.maximum(train_prior,1e-12)
    weight = (1/(5*prior))**.5 if weighting=='sqrt' else np.ones(5)
    expected = probs@np.arange(5)
    cv = StratifiedGroupKFold(3,shuffle=True,random_state=2026)
    for fit, hold in cv.split(probs,y,group):
        assert not set(group[fit]) & set(group[hold])
        candidates=[('native',hard),('MAP',probs.argmax(1))]
        # Correct weighted-training or balanced-softmax decision prior. Fit strength only on calibration groups.
        for a in (0.,.25,.5,.75,1.):
            adjusted = probs*prior**a if weighting=='balanced' else probs/weight**a
            candidates.append((f'prior_{a:g}',adjusted.argmax(1)))
        for label,s in [('expected',expected),('ordinal',ordinal)]:
            # Initialize via training-fold empirical label frequencies, then optimize ordered cutpoints.
            q = np.cumsum(np.bincount(y[fit],minlength=5)/len(fit))[:-1]
            cuts = np.quantile(s[fit],q)
            if label=='expected': cuts=np.array([.5,1.5,2.5,3.5])
            cuts=np.maximum.accumulate(cuts+np.arange(4)*1e-8)
            grid=np.unique(np.quantile(s[fit],np.linspace(0,1,81)))
            for _ in range(3):
                for k in range(4):
                    opts=grid[(grid > (cuts[k-1] if k else -np.inf)) & (grid < (cuts[k+1] if k<3 else np.inf))]
                    best=utility(y[fit],np.searchsorted(cuts,s[fit],side='right'))
                    for v in opts:
                        test=cuts.copy();test[k]=v
                        val=utility(y[fit],np.searchsorted(test,s[fit],side='right'))
                        if val>best+1e-12: best=val;cuts[k]=v
            candidates.append((label+'_thresholds:'+','.join(map(str,cuts)),np.searchsorted(cuts,s,side='right')))
        name,p=max(candidates,key=lambda kv: utility(y[fit],kv[1][fit]))
        result[hold]=p[hold]; details.append({'rule':name,'n_fit':len(fit),'n_hold':len(hold)})
    return result,details


def gpu_eval(run, c, data, a, dest):
    from .dataset import PairedTransform, RetinaDataset
    from .train import loader, ordinal_score, scores, seed_everything
    exp=c.get('experiment')
    if exp is None: return {}
    model=ExperimentalHRNet(exp,pretrained=False,head_norm=c['head_norm'])
    ckpt=torch.load(run/'last.pt',map_location='cpu',weights_only=True)
    if ckpt['epoch']!=c['epochs']: raise ValueError('Incomplete checkpoint')
    model.load_state_dict(ckpt['ema'],strict=True); del ckpt
    device=torch.device(a.device)
    model=model.to(device).eval()
    if c.get('channels_last'): model.backbone.to(memory_format=torch.channels_last)
    seed_everything(c['seed'],c.get('deterministic',False))
    ds=RetinaDataset(ROOT,data['indices'],PairedTransform(c['size'],train=False,clahe=c['clahe']))
    args=argparse.Namespace(batch_size=c['batch_size'],workers=a.workers,device=a.device)
    use_tta=exp in TTA_PRESETS
    captured=[]; outs=[]; probs4=[];probs8=[]; ids=[]
    hook=model.classifier.register_forward_pre_hook(lambda _,x:captured.append(x[0].detach().float().cpu()))
    try:
        with torch.inference_mode():
            for x,mask,y,idx in loader(ds,args,False,c['seed']):
                x=x.to(device,non_blocking=True,memory_format=torch.channels_last)
                mask=mask.to(device,non_blocking=True)
                with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda' and c['amp']=='bf16'):
                    o=model(x,mask)
                outs.append(o.float().cpu());ids.append(idx.numpy())
    finally: hook.remove()
    if not np.array_equal(np.concatenate(ids),data['indices']): raise ValueError('Validation index mismatch')
    native=torch.cat(outs).to(device)
    hard=predict(native,c['loss']).cpu().numpy()
    if not np.array_equal(hard,data['predictions']): raise ValueError('Final validation predictions not reproduced')
    feat=torch.cat(captured).to(device);d=model.classifier.score.global_readout.in_features;g,r=feat[:,:d],feat[:,d:]
    result={}
    with torch.inference_mode():
        def head(gg,rr):
            with torch.autocast(device_type=device.type,enabled=False):
                return torch.cat([model.classifier(torch.cat((gg[i:i+c['batch_size']],rr[i:i+c['batch_size']]),dim=-1)) for i in range(0,len(gg),c['batch_size'])])
        rebuilt=head(g,r)
        if not torch.allclose(rebuilt,native,rtol=1e-5,atol=1e-5): raise ValueError('Classifier reconstruction mismatch')
        variants={'no_global':(torch.zeros_like(g),r),'no_regional':(g,torch.zeros_like(r)),
                  'constant_regional':(g,r.mean(0,keepdim=True).expand_as(r))}
        for seed in range(2026,2031):
            perm=torch.as_tensor(np.random.default_rng(seed).permutation(len(r)),device=device)
            variants[f'permuted_{seed}']=(g,r[perm])
        saved={}
        for label,(gg,rr) in variants.items():
            o=head(gg,rr);p=predict(o,c['loss']).cpu().numpy();q=ordinal_score(o,c['loss'],model.classifier).cpu().numpy()
            result[label]=scores(data['labels'],p,q);saved[label]=p
        if getattr(model.classifier.score,'gate',None) is not None:
            a_gate=model.classifier.score.gate(feat).sigmoid().cpu().numpy()
            result['gate']={'mean':float(a_gate.mean()),'std':float(a_gate.std()),'p05':float(np.quantile(a_gate,.05)),'p95':float(np.quantile(a_gate,.95))}
        if use_tta:
            for x,mask,_,_ in loader(ds,args,False,c['seed']):
                x=x.to(device,non_blocking=True);mask=mask.to(device,non_blocking=True)
                ps=[]
                for flip in (False,True):
                    xx=x.flip(-1) if flip else x; mm=mask.flip(-1) if flip else mask
                    for k in range(4):
                        xt=torch.rot90(xx,k,(-2,-1)).contiguous(memory_format=torch.channels_last)
                        mt=torch.rot90(mm,k,(-2,-1)).contiguous()
                        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=='cuda' and c['amp']=='bf16'):
                            o=model(xt,mt)
                        ps.append(probabilities(o,c['loss']))
                probs4.append(torch.stack(ps[:4]).mean(0).cpu().numpy())
                probs8.append(torch.stack(ps).mean(0).cpu().numpy())
            for name,parts in [('tta4',probs4),('tta8',probs8)]:
                p=np.concatenate(parts);saved[name+'_probs']=p
                q=p@np.arange(5); h=(p[:,::-1].cumsum(1)[:,::-1][:,1:]>=.5).sum(1) if c['loss'] in ('coral','coral_nll') else p.argmax(1)
                result[name]=scores(data['labels'],h,q);saved[name]=h
    np.savez_compressed(dest/'gpu_predictions.npz',**saved)
    (dest/'gpu_metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    del model
    if device.type=='cuda': torch.cuda.empty_cache()
    return result


def main():
    from .train import load_fold, scores
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpu',action='store_true');p.add_argument('--device',default='cuda');p.add_argument('--workers',type=int,default=10)
    p.add_argument('--resamples',type=int,default=10000);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    df=pd.read_csv(ROOT/'labels.csv'); split_hash=hashlib.sha256(SPLITS.read_bytes()).hexdigest()
    registry=list(csv.DictReader(open('cluster/final_experiments.tsv'),delimiter='\t'))
    records={};summary=[];missing=[];errors=[]
    for run in [FINAL/r['id'] for r in registry]+[MODERN/r for r in REFS]:
        if not (run/'metrics.json').is_file():missing.append(run.name);continue
        c=json.loads((run/'config.json').read_text());m=json.loads((run/'metrics.json').read_text())
        if c['split_sha256']!=split_hash or m['checkpoint']!='final_ema' or c['pilot']:raise ValueError(run)
        tr,va,labels=load_fold(ROOT,SPLITS,c['fold'])
        with np.load(run/'predictions.npz',allow_pickle=False) as z:data={k:z[k] for k in z.files}
        y=data['labels'];h=data['predictions'];o=data['ordinal_scores']
        if not np.array_equal(data['indices'],va) or not np.array_equal(y,df.label.to_numpy()[va]):raise ValueError(run)
        group=df.group.to_numpy()[va]; prior=np.bincount(labels,minlength=5)/len(labels)
        if c['loss']=='mse':continue
        probs=probabilities(torch.from_numpy(data['outputs']),c['loss']).numpy()
        dest=a.output/run.name;dest.mkdir()
        pred,details=crossfit(y,group,probs,h,o,prior,c['class_weighting'])
        result={'native':scores(y,h,o),'map':scores(y,probs.argmax(1),o),'calibrated_crossfit':scores(y,pred,o),'calibration_rules':details}
        if c['class_weighting']=='balanced':result['natural_prior_map']=scores(y,(probs*prior).argmax(1),o)
        for label,hard in [('native',h),('map',probs.argmax(1)),('calibrated_crossfit',pred)]:
            pr,re,f1,sup=precision_recall_fscore_support(y,hard,labels=list(range(5)),zero_division=0)
            result[label]['per_class']=dict(precision=pr.tolist(),recall=re.tolist(),f1=f1.tolist(),support=sup.tolist())
        np.savez_compressed(dest/'decoders.npz',indices=va,labels=y,native=h,map=probs.argmax(1),calibrated=pred,probabilities=probs)
        if a.gpu and c.get('experiment') and (run.parent==FINAL or c['experiment'] in TTA_PRESETS):
            try:result.update(gpu_eval(run,c,data,a,dest))
            except Exception as exc:
                if torch.cuda.is_available(): torch.cuda.empty_cache()
                errors.append({'run':run.name,'error':str(exc)});print('GPU audit error',run.name,repr(exc),flush=True)
        (dest/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        records[run.name]={'fold':c['fold'],'y':y,'group':group,'pred':h,'cal':pred,'probs':probs,'ordinal':o}
        for mode,metrics in result.items():
            if isinstance(metrics,dict) and 'qwk' in metrics:
                summary.append(dict(run=run.name,fold=c['fold'],mode=mode,**{k:metrics[k] for k in ('qwk','macro_f1','accuracy','auc_0_vs_1')}))
        print(run.name,result['native']['qwk'],result['native']['macro_f1'],result['native']['accuracy'],flush=True)
    # Prespecified equal-weight ensembles; no learned weights and no test data.
    ensembles={
      'ensemble_hrnet_vqc':['C_n30_multiattreg05_vqc','C_n30_linpool_vqc','C_n30_auxdecay_vqc'],
      'ensemble_vqc_ce_rps':['C_n30_multiattreg05_vqc','C_final_ce_vqc','C_final_rps_vqc'],
      'ensemble_matched':['C_n30_multiattreg05_vqc','C_n30_multiattreg05_trig','C_final_rps_vqc','C_final_rps_trig'],
      'ensemble_dino_hrnet_vqc':['C_n30_multiattreg05_vqc','C_final_dino_vqc'],
    }
    for name,names in ensembles.items():
        if not all(n in records for n in names):continue
        rr=[records[n] for n in names];y=rr[0]['y'];grp=rr[0]['group']
        assert all(r['fold']==0 and np.array_equal(r['y'],y) and np.array_equal(r['group'],grp) for r in rr)
        probs=np.mean([r['probs'] for r in rr],axis=0);o=probs@np.arange(5);h=probs.argmax(1)
        m=scores(y,h,o);summary.append(dict(run=name,fold=0,mode='ensemble_MAP',**{k:m[k] for k in ('qwk','macro_f1','accuracy','auc_0_vs_1')}))
        np.savez_compressed(a.output/(name+'.npz'),labels=y,predictions=h,probabilities=probs)
    pd.DataFrame(summary).to_csv(a.output/'summary.csv',index=False)
    # Paired group bootstrap. Identical resample counts across runs on the same fold.
    comparisons=[]
    for name,r in records.items():
        if not name.startswith('C_final_'):continue
        if '_vqc' in name:
            match=name.replace('_vqc','_trig')
            if match in records:comparisons.append((name,match))
        if r['fold']==0:
            baseline='C_n30_multiattreg05_'+('vqc' if '_vqc' in name else 'trig')
        else:baseline='C_final_base_'+('vqc' if '_vqc' in name else 'trig')+'_f1'
        if baseline!=name and baseline in records:comparisons.append((name,baseline))
    # Add the prespecified decoder and branch-removal contrasts. Each pseudo-record shares the same labels/groups.
    raw_records = dict(records)
    for name,r in raw_records.items():
        if not name.startswith('C_final_') and name not in REFS[:2]: continue
        for mode,hard in [('calibrated',r['cal']),('MAP',r['probs'].argmax(1))]:
            key=name+':'+mode
            records[key]={**r,'pred':hard}
            comparisons.append((key,name))
        gpu_file=a.output/name/'gpu_predictions.npz'
        if gpu_file.exists():
            with np.load(gpu_file,allow_pickle=False) as z:
                for mode in ('no_global','no_regional','constant_regional','tta4','tta8'):
                    if mode not in z:continue
                    key=name+':'+mode;records[key]={**r,'pred':z[mode].copy()}
                    comparisons.append((name,key) if mode in ('no_global','no_regional','constant_regional') else (key,name))
    boot={}
    for fold in sorted({r['fold'] for r in records.values()}):
        names=[n for n,r in records.items() if r['fold']==fold]; ref=records[names[0]]
        _,g=np.unique(ref['group'],return_inverse=True);ng=int(g.max()+1)
        mats=[]
        for n in names:
            r=records[n];assert np.array_equal(r['y'],ref['y']) and np.array_equal(r['group'],ref['group'])
            mats.append(np.bincount(g*25+r['y']*5+r['pred'],minlength=ng*25).reshape(ng,25))
        mat=np.concatenate(mats,axis=1).astype(np.float32)
        rng=np.random.default_rng(2026);samples=[]
        for start in range(0,a.resamples,128):
            b=min(128,a.resamples-start);ix=rng.integers(0,ng,(b,ng));cnt=np.bincount((ix+np.arange(b)[:,None]*ng).ravel(),minlength=b*ng).reshape(b,ng).astype(np.float32)
            cms=(cnt@mat).reshape(b,len(names),5,5);samples.append(cm_metrics(cms))
        samples=np.concatenate(samples)
        for i,n in enumerate(names):boot[n]=samples[:,i]
    rows=[]
    for x,z in comparisons:
        r,s=records[x],records[z];assert r['fold']==s['fold']
        d=hard_metrics(r['y'],r['pred'])-hard_metrics(s['y'],s['pred']);delta=boot[x]-boot[z]
        for k,metric in enumerate(('qwk','macro_f1','accuracy')):
            lo,hi=np.quantile(delta[:,k],[.025,.975]);rows.append(dict(model=x,control=z,fold=r['fold'],metric=metric,delta=d[k],ci_low=lo,ci_high=hi))
    pd.DataFrame(rows).to_csv(a.output/'contrasts.csv',index=False)
    (a.output/'status.json').write_text(json.dumps(dict(completed=len(raw_records),completed_final=sum(n.startswith("C_final_") for n in raw_records),missing=missing,gpu_errors=errors,resamples=a.resamples,split_sha256=split_hash),indent=2))
    print('Audit complete',a.output,'missing',missing,'gpu_errors',errors,flush=True)

if __name__=='__main__':main()
