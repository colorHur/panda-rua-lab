"""Audit aggregate denominators, then recompute matched rates and delay costs."""
import json
from pathlib import Path

def report(data):
    for stage in ['primary','stress']:
        s=data[stage]
        print(stage,s['source_groups'],'sources')
        assert sum(s['group_recovery_histogram'].values())==s['source_groups']
        for i,method in enumerate(s['method_order']):
            total,d,u,n=[s[k][method] for k in ('all','drops','undropped','normal')]
            assert d['baseline_success']==0 and u['baseline_success']==u['n']
            assert d['recovered']==d['passes']==sum(
                int(pattern.split(',')[i])*count for pattern,count in s['group_recovery_histogram'].items())
            assert d['recovered']<=d['lift']<=d['n']
            for key in ('passes','passes240','n','interventions','success_lost','success_gained','induced'):
                assert total[key]==u[key]+d[key]
            assert total['passes']==total['baseline_success']+total['success_gained']-total['success_lost']
            fp=u['false_interventions']
            assert u['induced']<=u['false_open']<=fp<=u['n']
            delay=u['false_extra_steps_total']/data['hz']
            print(f"  {method:14s} recovery {d['recovered']}/{d['n']} ({d['recovered']/d['n']:.1%})"
                  f" | clean {n['passes']}/{n['n']} | unnecessary {fp}/{u['n']} ({fp/u['n']:.1%})"
                  f" | induced {u['induced']} | lost {u['success_lost']} | extra {delay:.2f}s on retained successes"
                  f" | all {total['passes']}/{total['n']} (old budget {total['passes240']})")

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    report(json.loads(Path(__file__).with_name('evidence.json').read_text()))
