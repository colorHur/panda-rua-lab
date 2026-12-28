"""Recompute rates from anonymous counts with only the Python standard library."""
from pathlib import Path
import json

def report(e):
    n=e['physical_drops']
    good=e['unassisted_success']
    assert n+good==e['scenarios']
    for name,m in e['methods'].items():
        rows=m['by_case']
        assert sum(x['pass400'] for x in rows.values())==m['passes']
        assert sum(x['pass240'] for x in rows.values())==m['passes240']
        assert m['rescues']==sum(rows[k]['pass400'] for k in ['near','early','repeat'])
        assert m['passes']==m['rescues']+good-m['lost']
        assert m['passes240']==m['rescues240']+good-m['lost240']
        assert m['false']==sum(rows[k]['interventions'] for k in ['normal','brief','noise'])
        assert m['induced']<=m['false']<=good
        print(f"{name:10s} recovered {m['rescues']}/{n} ({m['rescues']/n:.1%}), "
              f"unnecessary {m['false']}/{good} ({m['false']/good:.1%}), "
              f"induced {m['induced']}, passed {m['passes']}/{n+good}, old budget {m['passes240']}/{n+good}")
    times=e['latency']
    calls=times['request_ms']
    assert calls['n']==sum(e['methods']['rua']['tools'].values())==sum(times['charged_frames'].values())
    assert e['methods']['rua']['wait']==sum(int(k)*v for k,v in times['charged_frames'].items())
    print(f"Model requests {calls['n']}, median {calls['median']:.2f} ms, P95 {calls['p95']:.2f} ms")
    for key in ['zero','fixed600']:
        print(key,sum(s[key] for s in e['stress'].values()),'/',n)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    report(json.loads(Path(__file__).with_name('evidence.json').read_text()))
