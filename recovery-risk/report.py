"""Recompute trajectory rates and lead-time medians from released counts (stdlib only)."""
from pathlib import Path
from statistics import median
import json

def summarize(item,margin):
    leads=[int(step) for step,count in item['alarm_lead_histogram'].items()
           for _ in range(count) if int(step)>=margin]
    bad=item['failed']
    good=item['succeeded']
    assert bad==item['silent']+item['premature']+sum(item['alarm_lead_histogram'].values())
    return (item['false_alarms']/good,(bad-len(leads))/bad,median(leads)/20 if leads else None)

if __name__=='__main__':
    evidence=json.loads(Path(__file__).with_name('evidence.json').read_text())
    for margin in [4,10,20]:
        print(f'Minimum warning time {margin/20:.2f}s')
        for name,item in evidence['blind'].items():
            fpr,fnr,lead=summarize(item,margin)
            print(f'{name:12}  FPR {fpr:6.2%}  missed or late {fnr:6.2%}  median {lead:.3f}s')
    print('Validation-only gap intervention',evidence['gap_timing'])
