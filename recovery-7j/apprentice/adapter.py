"""Low-rank residuals on a frozen Qwen3. No model download or base checkpoint writes."""
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .common import require
from .state import TOOLS


class LowRank(nn.Module):
    def __init__(self, base, rank=8):
        super().__init__()
        require(not base.weight.requires_grad,"frozen base required")
        self.base = base
        self.rank = rank
        d = base.weight.device
        self.left = nn.Parameter(torch.empty(rank,base.in_features,dtype=torch.float32,device=d))
        self.right = nn.Parameter(torch.zeros(base.out_features,rank,dtype=torch.float32,device=d))
        nn.init.kaiming_uniform_(self.left,a=math.sqrt(5))

    def forward(self,x):
        z = F.linear(F.linear(x.float(),self.left),self.right)
        return self.base(x)+(2*z).to(x.dtype)


def attach(model,kind):
    require(kind in ("head","qvh"),"bad adapter type")
    require(not any(p.requires_grad for p in model.parameters()),"base unfrozen or already patched")
    if kind=="qvh":
        layer = model.layers[-1]
        layer.q_proj = LowRank(layer.q_proj)
        layer.v_proj = LowRank(layer.v_proj)
    model.tool_head = LowRank(model.tool_head)
    return model


def detach(model):
    for obj,field in [(model.layers[-1],"q_proj"),(model.layers[-1],"v_proj"),(model,"tool_head")]:
        m = getattr(obj,field)
        if isinstance(m,LowRank):
            setattr(obj,field,m.base)
    require(not any(p.requires_grad for p in model.parameters()),"unexpected trainables")


def trainables(model):
    return {k:p for k,p in model.named_parameters() if p.requires_grad}


def snapshot(model):
    return {k:p.detach().cpu().clone() for k,p in trainables(model).items()}


@torch.no_grad()
def restore(model,delta):
    params = trainables(model)
    require(params.keys()==delta.keys() and bool(params),"adapter keys")
    for k,p in params.items():
        t=delta[k]
        require(p.shape==t.shape and t.dtype==torch.float32 and torch.isfinite(t).all().item(),"adapter shape or values")
        p.copy_(t)


def save_adapter(model,path,meta):
    with Path(path).open("xb") as f:
        torch.save(dict(delta=snapshot(model),meta=meta),f)


def read_adapter(path):
    checkpoint = torch.load(path,map_location="cpu",weights_only=True)
    require(set(checkpoint)=={"meta","delta"} and checkpoint["meta"]["tools"]==list(TOOLS),"checkpoint schema")
    return checkpoint


def tokenize(tok, states, device):
    batch = [tok.encode(s.text) for s in states]
    lengths = [len(x) for x in batch]
    require(min(lengths)>0 and max(lengths)<=256,"unexpected input length")
    ids = torch.tensor([x+[tok.pad_id]*(max(lengths)-len(x)) for x in batch],device=device,dtype=torch.long)
    return ids,torch.tensor(lengths,device=device,dtype=torch.long)


class Scorer:
    """One state in, eight pre-mask logits out. No simulator or teacher API."""
    def __init__(self,model,tok,device):
        self.model=model
        self.tok=tok
        self.device=device

    @torch.no_grad()
    def __call__(self,state):
        ids,sizes=tokenize(self.tok,[state],self.device)
        return self.model(ids,sizes)[0].cpu().tolist()
