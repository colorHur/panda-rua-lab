"""Fit and calibrate episode-level failure warnings. Test scores are evaluated separately."""
from pathlib import Path
import json, hashlib, sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
from torch import nn
from monitor import extract,first

SEEDS=(411,613,817)
LEAD=4

def read(p):
    return json.loads(Path(p).read_text())

def save(p,data):
    with Path(p).open('x') as f:
        json.dump(data,f,indent=2,allow_nan=False)

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load_data(folder,allowed):
    rows=[]
    for r in read(folder/'index.json'):
        assert r['fold'] in allowed
        file=folder/(r['id']+'.npz')
        assert sha(file)==r['sha']
        with np.load(file,allow_pickle=False) as v:
            assert set(v)=={'proprio','vision','estimate','action'}
            mask,rule,x=extract(v)
        assert len(x)==r['n'] and np.isfinite(x).all()
        rows.append(dict(r,mask=mask,rule=rule,x=x))
    return rows

def disjoint(rows):
    """A complete history of network features must not repeat across folds."""
    seen={}
    windows={}
    for r in rows:
        for key in ['group','seed','initial','prefix']:
            assert seen.setdefault((key,r[key]),r['fold'])==r['fold']
        for j in range(11,len(r['x'])):
            h=hashlib.sha256(r['x'][j-11:j+1].tobytes()).digest()
            assert windows.setdefault(h,r['fold'])==r['fold']
    return len(windows)

def fit(rows):
    assert all(r['fold']=='train' for r in rows)
    # Each episode with candidates contributes total mass 1, irrespective of its duration.
    blocks=[(r['x'][r['mask']],int(r['fail'])) for r in rows if r['mask'].any()]
    X=np.concatenate([a for a,_ in blocks])
    y=np.concatenate([np.full(len(a),b) for a,b in blocks])
    w=np.concatenate([np.full(len(a),1/len(a)) for a,_ in blocks])
    w=w/w.sum()
    mu=w@X
    sd=np.maximum(np.sqrt(w@((X-mu)**2)),.05)
    z=((X-mu)/sd).clip(-5,5)
    def loss(b):
        t=z@b[:-1]+b[-1]
        residual=w*(expit(t)-y)
        reg=.04
        return (w@(np.logaddexp(0,t)-y*t)+reg*.5*(b[:-1]@b[:-1]),
                np.r_[z.T@residual+reg*b[:-1],residual.sum()])
    opt=minimize(loss,np.zeros(z.shape[1]+1),jac=True,method='L-BFGS-B')
    assert opt.success
    model=dict(mu=mu,sd=sd,beta=opt.x)
    x,t,weights=[torch.tensor(a,dtype=torch.float32) for a in (z,y,w)]
    for seed in SEEDS:
        torch.manual_seed(seed)
        net=nn.Sequential(nn.Linear(x.shape[1],12),nn.Tanh(),nn.Linear(12,1))
        optim=torch.optim.AdamW(net.parameters(),lr=.012,weight_decay=.03)
        for _ in range(90):
            logits=net(x).flatten()
            objective=weights@nn.functional.binary_cross_entropy_with_logits(logits,t,reduction='none')
            optim.zero_grad()
            objective.backward()
            optim.step()
        for i,p in enumerate(net.parameters()):
            model[f'm{seed}_{i}']=p.detach().numpy()
    print('training episodes with candidates',len(blocks),'candidate steps',len(X))
    return model

def scores(mask,rule,x,model):
    z=((x-model['mu'])/model['sd']).clip(-5,5)
    beta=model['beta']
    out=dict(immediate=np.ones(len(x)),rule=rule,logit=expit(z@beta[:-1]+beta[-1]))
    nets=[]
    for seed in SEEDS:
        a,b,c,d=[model[f'm{seed}_{i}'] for i in range(4)]
        pred=expit((np.tanh(z@a.T+b)@c.T+d).ravel())
        nets.append(pred)
        out[f'seed{seed}']=pred
    out['ensemble']=np.mean(nets,axis=0)
    return {k:np.where(mask,v,-1.) for k,v in out.items()}

def scored(rows,model):
    for r in rows:
        r['scores']=scores(r['mask'],r['rule'],r['x'],model)

def assess(r,t,margin=LEAD):
    if not r['fail']: return 'tn' if t is None else 'fp'
    if t is None: return 'silent'
    if r['onset'] is None: return 'unmarked'
    if t<r['onset']: return 'early'
    if r['n']-t<margin: return 'late'
    return 'tp'

def decisions(rows,name,cut,hold):
    out=[]
    for r in rows:
        t=first(r['scores'][name],cut,hold)
        rec={k:r[k] for k in ('id','fold','group','fail','onset','confirmed','n','stop','mechanism','mm')}
        rec.update(alarm=t,verdict=assess(r,t),lead=None if t is None else r['n']-t)
        out.append(rec)
    return out

def stats(records,margin=LEAD):
    from collections import Counter
    c=Counter(assess(r,r['alarm'],margin) for r in records)
    good=c['fp']+c['tn']
    bad=len(records)-good
    leads=[r['lead'] for r in records if assess(r,r['alarm'],margin)=='tp']
    return dict(n=len(records),success=good,fail=bad,tp=c['tp'],fp=c['fp'],fn=bad-c['tp'],
                silent=c['silent'],early=c['early'],late=c['late'],unmarked=c['unmarked'],
                fpr=c['fp']/good if good else None,fnr=1-c['tp']/bad if bad else None,
                median_lead_s=float(np.median(leads)/20) if leads else None)

def select(rows,name):
    assert all(r['fold']=='val' for r in rows)
    if name=='immediate': return [.5,1]
    candidates=[]
    grid=np.arange(1,81)*.025 if name=='rule' else np.arange(1,51)*.02
    for cut in grid:
        for hold in (1,2,3,4):
            rec=decisions(rows,name,float(cut),hold)
            s=stats(rec)
            if s['fpr']<=.10:
                key=(s['tp'],-s['fp'],sum(r['lead'] for r in rec if r['verdict']=='tp'),-hold,float(cut))
                candidates.append((key,[float(cut),hold]))
    return max(candidates)[1] if candidates else [100.,1]

def train(folder,out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows=load_data(folder,{'train','val'})
    print('unique 12-step histories',disjoint(rows))
    train_rows=[r for r in rows if r['fold']=='train']
    val=[r for r in rows if r['fold']=='val']
    model=fit(train_rows)
    scored(val,model)
    out.mkdir()
    np.savez(out/'weights.npz',**model)
    selected={k:select(val,k) for k in val[0]['scores']}
    save(out/'thresholds.json',selected)
    metrics={k:stats(decisions(val,k,*v)) for k,v in selected.items()}
    save(out/'validation.json',metrics)
    for k,v in metrics.items(): print(k,selected[k],v)

if __name__=='__main__':
    if not __debug__: raise RuntimeError('assertions required')
    train(Path(sys.argv[1]),Path(sys.argv[2]))
