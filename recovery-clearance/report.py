"""Offline consistency checks and budget analysis. Python standard library only."""
import json
from pathlib import Path

def report(data):
    n=data['drops'];groups=data['groups'];arms=data['modes']
    assert n==4*groups and data['branches']==n*len(arms)
    assert data['normal']==data['noise']==groups and data['false_takeovers']==0
    for mode,r in arms.items():
        counts=r['completion'];by=r['by_case'];b=r['budgets']
        for steps,value in b.items():
            assert value==sum(c for t,c in counts.items() if int(t)<=int(steps))
        assert sum(by.values())==b['400']==n-sum(r['failures'].values())
        assert all(0<=c<=groups for c in by.values())
        assert 0<=b['400']-r['strict']<=r['any_hit']<=n
        assert sum(r['group_delta'].values())==groups
        assert b['400']-arms['legacy']['budgets']['400']==r['win']-r['loss']==sum(int(k)*v for k,v in r['group_delta'].items())
        e=r['events'];assert e['issue']==e['stale']+e['model'] and e['dispatch']==e['model']
        print(mode,b,'near',by['nearA']+by['nearB'],'contact-free',r['strict'],'paired + / -',r['win'],r['loss'])
    assert arms['matched']==arms['route'] and data['identical']==n
    for name,r in data['drift'].items():
        assert sum(r.values())==groups
        print(name,r)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('run without -O')
    report(json.loads(Path(__file__).with_name('evidence.json').read_text()))
