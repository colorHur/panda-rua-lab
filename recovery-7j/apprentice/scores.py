"""Decision-level imitation diagnostics. Never interpret these as physical task success."""
from collections import Counter,defaultdict
import numpy as np
from .common import require
from .state import TOOLS


def metrics(data, logits=None, hard=None):
    y=np.array(data.labels,dtype=int)
    a=np.array([s.mask for s in data.states],dtype=bool)
    ix=np.arange(len(y))
    active=a.sum(axis=1)>1
    require(a[ix,y].all() and active.any(),"no valid nontrivial decisions")
    out={}
    if logits is not None:
        q=np.array(logits,dtype=float)
        require(q.shape==a.shape and np.isfinite(q).all(),"invalid scores")
        raw=q.argmax(axis=1)
        masked=np.where(a,q,-np.inf)
        pred=masked.argmax(axis=1)
        nll=np.logaddexp.reduce(masked,axis=1)-masked[ix,y]
        out.update(raw_accuracy=float((raw==y).mean()),invalid=int((~a[ix,raw]).sum()),
                   invalid_nontrivial=int((~a[ix,raw]&active).sum()),
                   nll=float(nll[active].mean()))
    else:
        pred=np.asarray(hard,dtype=int)
    require(pred.shape==y.shape and a[ix,pred].all(),"illegal final selections")
    exact=pred==y
    by_episode=defaultdict(list)
    for key,ok in zip(data.keys,exact,strict=True):
        by_episode[key.rsplit("-",1)[0]].append(ok)
    cm=np.zeros((len(TOOLS),len(TOOLS)),dtype=int)
    np.add.at(cm,(y[active],pred[active]),1)
    valid=cm.sum(axis=1)>0
    macro=(cm.diagonal()[valid]/cm.sum(axis=1)[valid]).mean()
    after=np.asarray([s.stage=="PULSE" for s in data.states])
    out["recall"]={name:dict(hits=int(cm[i,i]),support=int(cm[i].sum()),
                   recall=float(cm[i,i]/cm[i].sum()) if valid[i] else None)
                   for i,name in enumerate(TOOLS)}
    out["after_pulse"]=dict(Counter(TOOLS[a]+"->"+TOOLS[b] for a,b in zip(y[after],pred[after])))
    out.update(total=len(y),correct=int(exact.sum()),accuracy=float(exact.mean()),
               nontrivial=int(active.sum()),nontrivial_correct=int(exact[active].sum()),
               nontrivial_accuracy=float(exact[active].mean()),macro_recall=float(macro),
               exact_episodes=sum(all(g) for g in by_episode.values()),episodes=len(by_episode),
               teacher_fallbacks=int(sum(data.fallbacks)),actions=list(TOOLS),confusion=cm.tolist(),
               counts=dict(Counter(TOOLS[i] for i in y)))
    return out


def majority(data):
    return np.bincount(data.labels,minlength=len(TOOLS)).astype(float).tolist()


def references(data,train):
    counts=majority(train)
    global_counts=np.zeros(len(TOOLS))
    by_mask=defaultdict(lambda: np.zeros(len(TOOLS)))
    for s,y in zip(train.states,train.labels,strict=True):
        if len(s.choices)>1:
            global_counts[y]+=1
            by_mask[s.choices][y]+=1
    matched=[by_mask.get(s.choices,global_counts) for s in data.states]
    return dict(rule=metrics(data,hard=data.rules),
                first=metrics(data,hard=[TOOLS.index(s.choices[0]) for s in data.states]),
                conditional=metrics(data,logits=np.log1p(matched)),
                active_frequency=metrics(data,logits=np.tile(np.log1p(global_counts),(len(data.labels),1))),
                frequency=metrics(data,logits=np.tile(np.log1p(counts),(len(data.labels),1))))
