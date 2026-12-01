"""Large-backbone GPU smoke: actual pretrained weights, full optimizer and EMA."""
import argparse
import gc
import time
import torch
from timm.utils import ModelEmaV3
from .model_experimental import ExperimentalHRNet
from .objectives import objective, probabilities


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--batch-size', type=int, default=16)
    a = p.parse_args()
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    for exp in ('final_dinolargefull_vqc', 'final_dinolargefull_trig', 'final_dinolargelinear_vqc', 'final_dinolargelinear_trig'):
        torch.manual_seed(42)
        torch.cuda.reset_peak_memory_stats()
        model = ExperimentalHRNet(exp, pretrained=True).cuda()
        model.backbone.to(memory_format=torch.channels_last)
        d = 1024 if 'largefull' in exp else 270
        assert model.backbone.adapter.out_channels == d
        assert model.projection.in_features == d
        assert model.classifier.score.global_readout.in_features == d
        ema = ModelEmaV3(model, decay=.999, use_warmup=True)
        optim = torch.optim.AdamW(model.parameters(), lr=1e-5)
        x = torch.randn(a.batch_size, 3, 448, 448, device='cuda').contiguous(memory_format=torch.channels_last)
        mask = torch.ones(a.batch_size, 1, 448, 448, device='cuda')
        mask[0, :, :, :224] = 0
        y = torch.arange(a.batch_size, device='cuda') % 5
        weights = torch.tensor([.53452,1.58114,1.15470,2.39046,2.39046], device='cuda')
        torch.cuda.synchronize(); start = time.monotonic()
        for step in range(3):
            optim.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(x, mask)
                loss = objective(out,y,model.spec.loss,weights) + .25*objective(model.aux_output,y,model.spec.loss,weights)
            model.aux_output = None
            assert torch.isfinite(loss) and torch.isfinite(out).all()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),50.,error_if_nonfinite=True)
            assert model.backbone.adapter.weight.grad.abs().sum() > 0
            assert model.projection.weight.grad.abs().sum() > 0
            optim.step(); ema.update(model,step=step+1)
        torch.cuda.synchronize(); seconds = (time.monotonic()-start)/3
        ema.module.eval()
        with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
            probs = probabilities(ema.module(x,mask),model.spec.loss)
        assert probs.shape == (a.batch_size,5) and torch.isfinite(probs).all()
        assert torch.allclose(probs.sum(1),torch.ones(a.batch_size,device='cuda'),atol=1e-5)
        print(f'PASS {exp} batch={a.batch_size} peak_GiB={torch.cuda.max_memory_allocated()/2**30:.2f} synthetic_s_per_step={seconds:.3f}',flush=True)
        del model,ema,optim,x,mask,y,weights,out,loss,probs,norm
        gc.collect();torch.cuda.empty_cache()

if __name__ == '__main__': main()
