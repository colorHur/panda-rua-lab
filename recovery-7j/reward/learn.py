"""Single-decision bandit on four measured branches. The continuation planner is fixed."""
import random
import time
import torch
from torch.nn import functional as F
from apprentice.adapter import trainables, snapshot, restore, save_adapter
from apprentice.common import require, save, digest, Data
from apprentice.fit import Cache
from apprentice.state import TOOLS

ACTIONS = ("RESET", "SCAN", "PULSE", "ASK")
IDS = [TOOLS.index(t) for t in ACTIONS]
SEED=78411
BATCH=24
KL=.06
EPOCHS=12


class Activations:
    def __init__(self,panel,model,tok):
        n=len(panel.states)
        self.panel=panel
        # Cache only frozen embeddings. No action or reward is added to the input.
        empty=Data(panel.states,[0]*n,[],[],[])
        self.cache=Cache(model,tok,empty,"cuda")
        self.r=torch.as_tensor(panel.rewards,device="cuda",dtype=torch.float32)
        self.reference=self.all_logits(model).detach()

    def policy(self,model,idx):
        return self.cache.logits(model,idx)[:,IDS]

    @torch.no_grad()
    def all_logits(self,model):
        n=len(self.panel.states)
        return torch.cat([self.policy(model,list(range(i,min(n,i+BATCH)))) for i in range(0,n,BATCH)])

    @torch.no_grad()
    def assess(self,model):
        q=self.all_logits(model)
        log_p=q.log_softmax(-1)
        p=log_p.exp()
        best=self.r.gather(1,q.argmax(1)[:,None])
        return dict(expected=float((p*self.r).sum(-1).mean()),greedy=float(best.mean()),
            kl=float((p*(log_p-self.reference.log_softmax(-1))).sum(-1).mean()),
            changes=int((q.argmax(1)!=self.reference.argmax(1)).sum()))


def loss(logits,reference,rewards,method,baseline=0.,generator=None):
    """Full-arm exact expectation or an unbiased one-action score-function gradient."""
    require(method in ("exact","sampled"),"unknown return objective")
    log_p=F.log_softmax(logits,dim=-1)
    p=log_p.exp()
    kl=(p*(log_p-reference.detach().log_softmax(-1))).sum(-1)
    if method=="sampled":
        action=torch.multinomial(p.detach(),1,generator=generator)
        chosen=rewards.detach().gather(1,action).flatten()
        target=(chosen-baseline).detach()*log_p.gather(1,action).flatten()
        control=float(chosen.mean())
    else:
        target=(p*rewards.detach()).sum(-1)
        control=baseline
    return (KL*kl-target).mean(),control


def train(method,model,trainset,val,meta,folder):
    randomizer=random.Random(SEED)
    gen=torch.Generator(device="cuda").manual_seed(SEED)
    params=list(trainables(model).values())
    opt=torch.optim.AdamW(params,lr=.0001,weight_decay=.01)
    baseline=0.
    rows=[]
    start=time.monotonic()
    for epoch in range(EPOCHS+1):
        objectives=[]
        if epoch:
            order=list(range(len(trainset.panel.states)))
            randomizer.shuffle(order)
            for at in range(0,len(order),BATCH):
                idx=order[at:at+BATCH]
                q=trainset.policy(model,idx)
                value,average=loss(q,trainset.reference[idx],trainset.r[idx],method,baseline,gen)
                baseline=.9*baseline+.1*average
                opt.zero_grad(set_to_none=True)
                value.backward()
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step()
                objectives.append(float(value.detach()))
        v=val.assess(model)
        rows.append(dict(epoch=epoch,val=v,train=trainset.assess(model),loss=objectives))
        if epoch==0 or v["expected"]>top[0]:
            top=v["expected"],epoch,snapshot(model)
        print(method,epoch,v,flush=True)
    restore(model,top[2])
    require(abs(val.assess(model)["expected"]-top[0])<1e-6,"selection failed")
    checkpoint=folder/(method+".pt")
    save_adapter(model,checkpoint,dict(**meta,bandit=method,bandit_epoch=top[1],bandit_seed=SEED))
    save(folder/(method+".json"),dict(rows=rows,epoch=top[1],seconds=time.monotonic()-start,
         checksum=digest(checkpoint),parameters=sum(x.numel() for x in params)))
