import sys, types, copy, tempfile
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from src.stage2 import train as t, model_hrnet as h, model_spatial as m
from src.stage2.check_experimental import Stub
m.HRNetBackbone=h.HRNetBackbone=Stub
torch.set_num_threads(1)
class FakeEma:
    def __init__(self, model, **kwargs): self.module=copy.deepcopy(model).eval()
    def update(self,model,**kwargs): self.module.load_state_dict(model.state_dict())
module=types.ModuleType('timm'); module.__version__='synthetic'; utils=types.ModuleType('timm.utils'); utils.ModelEmaV3=FakeEma; module.utils=utils
sys.modules['timm']=module; sys.modules['timm.utils']=utils
class DS(Dataset):
    def __init__(self,root,idx,transform): self.indices=idx
    def __len__(self): return len(self.indices)
    def __getitem__(self,i):
        n=int(self.indices[i]); g=torch.Generator().manual_seed(n)
        return torch.randn(3,8,8,generator=g),torch.ones(1,8,8),n%5,n

t.RetinaDataset=DS;t.PairedTransform=lambda *a,**kw:None
t.load_fold=lambda *a:(np.arange(30),np.arange(30,40),np.arange(30)%5)
with tempfile.TemporaryDirectory() as d:
    root=Path(d); split=root/'split.npz'; split.write_bytes(b'mock')
    common=['--output',d,'--splits',str(split),'--loss','coral','--epochs','2','--warmup','1','--workers','0','--batch-size','5','--device','cpu','--eval-every','1','--amp','off','--ema-warmup']
    for exp in [None,'residual_vqc','optim_vqc','aux25_vqc','attention_vqc','multi_vqc','fixed_vqc','boost_vqc']:
        name=exp or 'global';sys.argv=['train',*common,'--run-name',name]
        if exp:sys.argv+=['--experiment',exp]
        if exp=='boost_vqc':sys.argv+=['--global-checkpoint',str(root/'global'/'last.pt')]
        t.main()
        assert (root/name/'metrics.json').exists()
        print('INTEGRATION OK',name)
