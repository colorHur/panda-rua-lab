"""Frozen-prefix SFT. Pass separate train/validation caches and a fresh output folder."""
import time
import random

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .common import digest, require, save
from .scores import metrics
from .adapter import attach,detach,trainables,snapshot,restore,save_adapter,tokenize

BATCH=24
EPOCHS=12
SEEDS=[78031,78032,78033]


class Cache:
    """Cache frozen first 27 layers in host memory, always right-pad."""
    @torch.no_grad()
    def __init__(self,model,tok,data,device):
        self.data=data
        self.device=device
        self.labels=torch.tensor(data.labels,device=device,dtype=torch.long)
        self.mask=torch.tensor([s.mask for s in data.states],device=device,dtype=torch.bool)
        self.prefix=[None]*len(data.states)
        ids=sorted(range(len(data.states)),key=lambda i:len(data.states[i].text))
        for start in range(0,len(ids),BATCH):
            sub=ids[start:start+BATCH]
            batch,lens=tokenize(tok,[data.states[i] for i in sub],device)
            hidden=model.prefix(batch).cpu()
            for i,h,n in zip(sub,hidden,lens.tolist(),strict=True):
                self.prefix[i]=h[:n].clone()

    def batch(self,ids):
        items=[self.prefix[i] for i in ids]
        lens=torch.tensor([len(x) for x in items],device=self.device)
        return pad_sequence(items,batch_first=True).to(self.device),lens

    def logits(self,model,ids):
        return model.tool_head(model.tail(*self.batch(ids))).float()

    @torch.no_grad()
    def measure(self,model):
        batches=[]
        for pos in range(0,len(self.prefix),BATCH):
            ids=list(range(pos,min(pos+BATCH,len(self.prefix))))
            batches.append(self.logits(model,ids).cpu())
        return metrics(self.data,logits=torch.cat(batches).numpy())


def objective(q,mask,y):
    return 0.7*F.cross_entropy(q.masked_fill(~mask,-torch.inf),y)+0.3*F.cross_entropy(q,y)


def train(model,train,val,kind,seed,folder,base,epochs=EPOCHS):
    rng=random.Random(seed)
    torch.manual_seed(seed)
    attach(model,kind)
    params=list(trainables(model).values())
    opt=torch.optim.AdamW(params,lr=.001,weight_decay=.01)
    best,records=None,[]
    n=len(train.prefix)
    start=time.monotonic()
    for epoch in range(1,epochs+1):
        order=list(range(n))
        rng.shuffle(order)
        cumulative=0.
        for start_at in range(0,n,BATCH):
            ids=order[start_at:start_at+BATCH]
            q=train.logits(model,ids)
            loss=objective(q,train.mask[ids],train.labels[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            cumulative+=float(loss.item())*len(ids)
        result=val.measure(model)
        records.append(dict(epoch=epoch,train_loss=cumulative/n,val=result))
        print(kind,seed,epoch,round(cumulative/n,4),round(result["nll"],4),round(result["nontrivial_accuracy"],4),flush=True)
        if best is None or result["nll"]<best[0]:
            best=result["nll"],epoch,snapshot(model)
    restore(model,best[2])
    meta=dict(**base,kind=kind,seed=seed,epoch=best[1],parameters=sum(p.numel() for p in params))
    selected=val.measure(model)
    require(abs(selected["nll"]-best[0])<1.e-5,"failed to restore selected checkpoint")
    path=folder/f"{kind}-{seed}.pt"
    save_adapter(model,path,meta)
    report=dict(meta=meta,checkpoint=digest(path),curve=records,selected=selected,
                train=train.measure(model),seconds=time.monotonic()-start)
    save(path.with_suffix(".json"),report)
    detach(model)
    return dict(selected=selected,epoch=best[1],sha256=digest(path),params=meta["parameters"])
