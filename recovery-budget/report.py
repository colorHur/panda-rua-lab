"""Recompute rates, timing costs and paired deltas from anonymised counts."""
import json
from pathlib import Path
from collections import Counter
from fractions import Fraction

def grouped_interval(histogram):
    """Exact percentile bootstrap of the mean across sources, four cases per source."""
    count=sum(histogram.values())
    sums=Counter({0:1})
    for _ in range(count):
        nxt=Counter()
        for total,n in sums.items():
            for delta,freq in histogram.items():
                nxt[total+int(delta)] += n*freq
        sums=nxt
    result=[]
    for q in [Fraction(1,40),Fraction(39,40)]:
        seen=0
        for v,n in sorted(sums.items()):
            seen+=n
            if seen>=q*(count**count):
                result.append(100*v/(4*count));break
    return result

def report(a):
    hz=a['control_hz']
    assert hz==20 and a['physics_hz']==25*hz
    n=a['splits']['test']['drops']
    pairs=a['splits']['test']['pairs']
    pre=a['predecision_contacts']
    assert n==4*a['groups']['test'] and a['normal']['n']==a['groups']['test']
    assert sum(a['pair_profiles'].values())==pairs
    assert a['first_tick_contacts']<=pre and a['prefix_contacts']==0
    assert a['normal']['passed']==a['normal']['n'] and a['normal']['takeovers']==0
    for split,fold in a['splits'].items():
        assert fold['cases']==fold['drops'] and fold['branches']==fold['cases']+fold['pairs']
        if split!='test':
            assert fold['branches']-fold['before']==a['training_records' if split=='train' else 'val_records']
    assert set(a['results'])=={'240','300','360','380','400'}
    for z in a['calls'].values():assert z['n']==pairs*len(a['results'])
    for key,arms in a['results'].items():
        assert set(arms)=={'fixed','timed','value','raw','rua','passive'}
        print(f"Deadline {int(key)/hz:g}s  ·  best available {a['rescue_ceiling'][key]}/{n}")
        for mode,r in arms.items():
            count,hit=r['rescued'],r['contacts']
            assert count<=a['rescue_ceiling'][key]<=n-pre
            assert hit+count<=n and r['pair_contact']==hit-pre
            assert 0<=r['pair_pass']<=pairs and sum(r['tools'].values())==pairs
            assert 0<=r['success_steps']<=r['control_steps']<=int(key)*n
            assert (count==0)==(r['success_steps']==0)
            if mode not in ('passive','value'):
                comp=a['value_vs'][key][mode]
                delta=arms['value']['rescued']-count
                assert delta==comp['value_wins']-comp['value_losses']
                assert sum(comp['source_deltas'].values())==a['groups']['test']
                assert delta==sum(int(k)*v for k,v in comp['source_deltas'].items())
                assert comp['value_wins']+comp['value_losses']<=comp['tool_diff']<=pairs
            success=f"{r['success_steps']/count/hz:.3f}s" if count else 'n/a'
            print(f"{mode:8} rescued {count:2}/{n} {count/n:5.1%}   contacts {hit}/{n} {hit/n:5.1%}   "
                  f"mean occupancy {r['control_steps']/hz/n:.3f}s   mean on success {success}")
        lo,hi=grouped_interval(a['value_vs'][key]['fixed']['source_deltas'])
        print(f"Value minus conservative, descriptive source bootstrap 95% [{lo:.1f}, {hi:.1f}] pp")

if __name__=='__main__':
    if not __debug__:raise RuntimeError('run without -O')
    report(json.loads(Path(__file__).with_name('evidence.json').read_text()))
