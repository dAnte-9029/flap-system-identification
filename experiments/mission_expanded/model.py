"""Original architectures with optional extra control columns for the mixed contract."""
import os
os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES']='0'
import subprocess
import torch
from torch import nn
from paths import *
sys.path.insert(0,str(V8))
from engine import make as original, rate as original_rate
from baselines import SequenceBaseline
from frequency import predict

PHASE={'M5','M6','AngTanh','Transformerphase'}
LATENT={'M5','M5plain','M6','AngTanh'}

def gpu():
    torch.set_num_threads(1)
    actual=str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')
    device=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    assert torch.cuda.device_count()==1 and actual==device.lower().removeprefix('gpu-')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.mha.set_fastpath_enabled(False)
    return device

def extend(layer,n):
    dest=nn.Linear(n,layer.out_features,bias=layer.bias is not None)
    with torch.no_grad():
        dest.weight.zero_();dest.weight[:,:layer.in_features].copy_(layer.weight)
        if layer.bias is not None:dest.bias.copy_(layer.bias)
    return dest

class MixedTransformer(SequenceBaseline):
    def forward(self,h,tape):
        y0=h[:,-1,:8]
        ctx=torch.cat((y0,self.enc(h)[1][0]),dim=-1)
        tokens=self.project(torch.cat((ctx[:,None].expand(-1,50,-1),tape[:,:,:5]),-1))
        tokens=tokens+self.phase(tape[:,:,5:])+self.position
        for layer in self.layers:tokens=layer(tokens,src_mask=self.mask,is_causal=True)
        return y0[:,None]+self.output(tokens)

def make(model,mixed=False):
    if model=='M5plain':
        net=original('M5')  # Match all 2,256 parameters; its four phase inputs are held at zero.
    elif mixed and model=='Transformerphase':
        net=MixedTransformer(model)
    else:net=original(model)
    if not mixed:return net
    assert model in ('M5','Transformerphase')
    enc=net.enc
    net.enc=nn.GRU(15,16,batch_first=True)
    with torch.no_grad():
        for name,old in enc.named_parameters():
            new=getattr(net.enc,name)
            if name=='weight_ih_l0':
                new.zero_();new[:,:13].copy_(old)
            else:new.copy_(old)
    if model=='M5':
        # Tape for this model is [three references, four phase columns, yaw add, mode gate].
        net.input=extend(net.input,9)
    else:net.project=extend(net.project,29)
    return net

def rate(step,schedule):
    if step<=3200:return original_rate(step,schedule)
    return .00001 if schedule=='S2' else .0001

def types(arm):
    return ('old' if arm in ('D0','D1') else 'mixed' if arm=='mixed' else 'mission')

def tapes(b,stat,clock,model,mixed=False):
    s={k:np.asarray(v,dtype='f4') for k,v in stat.items()}
    yn=(b['y']-s['ym'])/s['ys'];un=(b['u']-s['um'])/s['us']
    components=[yn,b['head'],un]
    tape=[un[:,26:]]
    if mixed:
        extra=(b['extra']-s['em'])/s['es'];components.append(extra)
        if model=='Transformerphase':tape.append(extra[:,26:])
    if model=='M5plain':tape.append(np.zeros((len(un),50,4),dtype='f4'))
    if model in PHASE:
        _,phi=predict(b['u'][:,:,2],b['phase'][:,25],clock)
        tape.append(np.stack([np.cos(phi),np.sin(phi),np.cos(2*phi),np.sin(2*phi)],-1).astype('f4'))
    if mixed and model=='M5':tape.append(extra[:,26:])
    return np.concatenate(components,-1),np.concatenate(tape,-1)

def tensor(a):return torch.as_tensor(a,device='cuda:0')
