"""Evaluate the saved V2 EMA on validation with regional readout ablations."""
import argparse
import json
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch.utils.data import DataLoader
from .dataset import PairedTransform, RetinaDataset
from .model_spatial import SpatialHRNetClassifier
from .train import load_fold, scores, ordinal_score
from .objectives import predict

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--root',type=Path,default=Path('sl2026-retina-set-c'))
    p.add_argument('--splits',type=Path,default=Path('outputs/stage2/cv_splits.npz'))
    p.add_argument('--device',default='cuda')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    c=json.loads((a.run/'config.json').read_text()); metrics=json.loads((a.run/'metrics.json').read_text())
    assert c['architecture'].startswith('residual_') and c['loss']=='coral' and not c['pilot']
    assert c['split_sha256']==hashlib.sha256(a.splits.read_bytes()).hexdigest()
    _,va,_=load_fold(a.root,a.splits,c['fold'])
    ds=RetinaDataset(a.root,va,PairedTransform(c['size'],train=False,clahe=c['clahe']))
    model=SpatialHRNetClassifier(c['architecture'],'coral',False,c['head_norm']).to(a.device).eval()
    ckpt=torch.load(a.run/'last.pt',map_location='cpu',weights_only=True)
    assert ckpt['epoch']==c['epochs']
    model.load_state_dict(ckpt['ema'])
    captured=[]; yy=[]; ids=[]; normal=[]
    hook=model.classifier.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach().cpu()))
    amp=c['amp']!='off' and a.device.startswith('cuda'); dtype=torch.bfloat16 if c['amp']=='bf16' else torch.float16
    for x,mask,y,idx in DataLoader(ds,batch_size=c['batch_size'],num_workers=a.workers,shuffle=False):
        with torch.autocast(device_type='cuda',dtype=dtype,enabled=amp):
            o=model(x.to(a.device),mask.to(a.device))
        normal.append(o.float().cpu()); yy.append(y.numpy()); ids.append(idx.numpy())
    hook.remove()
    features=torch.cat(captured).to(a.device); y=np.concatenate(yy); ids=np.concatenate(ids)
    assert np.array_equal(ids,va)
    g,r=features[:,:270],features[:,270:]
    result={}; saved={'indices':ids,'labels':y}
    def add(name,out):
        hard=predict(out,'coral').cpu().numpy(); ordinal=ordinal_score(out,'coral',model.classifier).cpu().numpy()
        result[name]=scores(y,hard,ordinal); saved[name+'_predictions']=hard; saved[name+'_scores']=ordinal
    add('normal',torch.cat(normal).to(a.device))
    def evaluate(name,gg,rr):
        with torch.autocast(device_type='cuda',dtype=dtype,enabled=amp):
            out=model.classifier(torch.cat((gg,rr),-1))
        add(name,out)
    evaluate('no_regional',g,torch.zeros_like(r)); evaluate('no_global',torch.zeros_like(g),r)
    for seed in range(2026,2031):
        perm=np.random.default_rng(seed).permutation(len(r))
        evaluate(f'permuted_{seed}',g,r[torch.as_tensor(perm,device=r.device)])
    with torch.autocast(device_type='cuda',enabled=False):
        w=model.classifier.score.weight.float(); sg=(g.float()@w[:,:270].T).flatten(); sr=(r.float()@w[:,270:].T).flatten()
    result['diagnostics']={'global_rms':sg.square().mean().sqrt().item(),'regional_rms':sr.square().mean().sqrt().item(),
                           'global_std':sg.std(unbiased=False).item(),'regional_std':sr.std(unbiased=False).item(),
                           'original_reported_qwk':metrics['qwk'], 'prediction_agreement_normal_vs_saved':None}
    with np.load(a.run/'predictions.npz') as prev:
        assert np.array_equal(prev['indices'],ids) and np.array_equal(prev['labels'],y)
        result['diagnostics']['prediction_agreement_normal_vs_saved']=float(np.mean(prev['predictions']==saved['normal_predictions']))
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'metrics.json').write_text(json.dumps(result,indent=2)); np.savez_compressed(a.output/'predictions.npz',**saved)
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
