"""Held-out episode scoring, grouped uncertainty and online alert timing."""
import sys
from pathlib import Path
from collections import Counter
import numpy as np
from risk import read,save,sha,load_data,disjoint,scored,decisions,stats,assess,LEAD

def summarize(rec):
    tp=[r for r in rec if r['verdict']=='tp']
    def median(v): return float(np.median(v)) if v else None
    return dict(overall=stats(rec),
        margins={str(k):stats(rec,k) for k in (1,4,10,20)},
        mechanisms={k:stats([r for r in rec if r['mechanism']==k]) for k in sorted({r['mechanism'] for r in rec})},
        by_stop={k:stats([r for r in rec if r['stop']==k]) for k in sorted({r['stop'] for r in rec})},
        after_event=stats([r for r in rec if r['onset'] is not None]),
        no_event=stats([r for r in rec if r['onset'] is None]),
        confirmed_tp=sum(r['alarm']>=r['confirmed'] for r in tp),
        unlabelled_failures=sum(r['fail'] and r['onset'] is None for r in rec),
        median_delay_s=median([(r['alarm']-r['onset'])/20 for r in tp]),
        lead_range_s=[min(r['lead'] for r in tp)/20,max(r['lead'] for r in tp)/20] if tp else [])

def uncertainty(pred):
    groups=sorted({r['group'] for r in pred['rule']})
    draw=np.random.default_rng(812).integers(0,len(groups),(5000,len(groups)))
    rates={}
    for name,rec in pred.items():
        counts=[]
        for g in groups:
            s=stats([r for r in rec if r['group']==g])
            counts.append([s[k] for k in ('fp','success','fn','fail')])
        a=np.array(counts)[draw].sum(1)
        rates[name]=a[:,::2]/np.where(a[:,1::2]>0,a[:,1::2],np.nan)
    rates['ensemble_minus_rule']=rates['ensemble']-rates['rule']
    return {k:dict(zip(('fpr','fnr'),np.nanquantile(v,[.025,.975],axis=0).T.tolist())) for k,v in rates.items()}

def evaluate(dev,held,model,dest):
    rows=load_data(held,{'test','legacy'})
    allrows=load_data(dev,{'train','val'})+rows
    print('unique windows',disjoint(allrows))
    assert len({r['id'] for r in allrows})==len(allrows)
    with np.load(model/'weights.npz') as f: scored(rows,dict(f))
    cuts=read(model/'thresholds.json')
    dest.mkdir()
    for fold in ('legacy','test'):
        batch=[r for r in rows if r['fold']==fold]
        pred={k:decisions(batch,k,*v) for k,v in cuts.items()}
        report={k:summarize(v) for k,v in pred.items()}
        save(dest/(fold+'_detail.json'),pred)
        save(dest/(fold+'.json'),report)
        save(dest/(fold+'_ci.json'),uncertainty(pred))
        print(fold,Counter(r['stop'] for r in batch))
        for name in report: print(name,report[name]['overall'])
        scores={r['id']+'_'+k:v for r in batch for k,v in r['scores'].items()}
        np.savez_compressed(dest/(fold+'_series.npz'),**scores)

if __name__=='__main__':
    if not __debug__: raise RuntimeError('assertions required')
    evaluate(*(Path(p) for p in sys.argv[1:]))
