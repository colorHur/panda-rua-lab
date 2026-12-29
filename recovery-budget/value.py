"""Supervised, one-decision, action-conditional value learning. No policy gradient."""
from collections import Counter
import torch
from torch import nn

def features(pose,tool):
    x,y,_,yaw=pose
    if tool not in ('GRAB','SHIFT'):raise ValueError('unsupported action')
    return [(1000*x-105)/25,(1000*y-92)/6,yaw/.08,float(tool=='SHIFT')]

class Value(nn.Module):
    """Three terminal classes plus separate completion/contact time heads."""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(4,16),nn.Tanh(),nn.Linear(16,5))
    def forward(self,x,remaining):
        h=self.net(x)
        p=h[:,:3].softmax(-1)
        # Event CDFs must not decrease when more time becomes available.
        duration=200+60*h[:,3]
        impact=60+30*h[:,4]
        times=torch.stack([duration,impact],1)
        return p[:,:2]*torch.sigmoid((remaining[:,None]-times)/3),h,times

def batch(rows):
    counts=Counter(r['group'] for r in rows)
    feats=[];labels=[];weights=[]
    for r in rows:
        feats.append(features(r['pose'],r['action']))
        labels.append([r['event'],r['duration'],r['limit']])
        weights.append(1/counts[r['group']]/len(counts))
    return torch.tensor(feats,dtype=torch.float32),torch.tensor(labels),torch.tensor(weights)

def loss(net,data):
    x,labels,w=data
    event,duration,limit=labels.T
    # Expand only observed horizons. Never label an unseen future as failure.
    grid=torch.arange(80,276,4)
    idx,col=torch.where(grid[None,:]<=limit[:,None])
    budget=grid[col];z=event[idx];d=duration[idx]
    prob,h,times=net(x[idx],budget)
    target=(z[:,None]==torch.arange(2)) & (d<=budget)[:,None]
    brier=(prob-target.float()).square().sum(1)
    aux=nn.functional.cross_entropy(h[:,:3],z,reduction='none')
    aux=aux+(((times-d[:,None])/30).square()*(z[:,None]==torch.arange(2))).sum(1)
    wt=w[idx]/torch.bincount(idx)[idx]
    return ((brier+.12*aux)*wt).sum(),(brier*wt).sum()

def train(train_rows,val_rows,seed=611):
    if {r['group'] for r in train_rows}&{r['group'] for r in val_rows}:raise ValueError('group overlap')
    torch.manual_seed(seed)
    net=Value();opt=torch.optim.AdamW(net.parameters(),lr=.015,weight_decay=.01)
    a,b=batch(train_rows),batch(val_rows)
    trace=[];best=float('inf')
    for step in range(1,501):
        opt.zero_grad()
        objective,_=loss(net,a);objective.backward();opt.step()
        if step%10==0:
            with torch.no_grad():
                tr=float(loss(net,a)[1]);va=float(loss(net,b)[1])
                trace.append([step,tr,va])
                if va<best:
                    state={k:v.detach().clone() for k,v in net.state_dict().items()}
                    best=va;epoch=step
    net.load_state_dict(state)
    return net.eval(),epoch,trace

@torch.no_grad()
def quote(net,pose,tools,remaining):
    if not tools or remaining<=0:raise ValueError('invalid tool query')
    p,_,times=net(torch.tensor([features(pose,a) for a in tools],dtype=torch.float32),
                  torch.full((len(tools),),remaining))
    result={}
    for a,(s,c),t in zip(tools,p.tolist(),times[:,0].tolist()):
        cost=min(remaining,max(0.,t))
        result[a]=dict(success=s,contact=c,steps=t,score=s-2*c-.08*cost/260)
    return result
