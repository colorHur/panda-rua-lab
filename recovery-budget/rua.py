"""RUA tool contract. The caller supplies a local completion function."""
from value import quote
from agent import BUDGETS
import time

def prompt(receipt,remaining,values=None):
    x,y,_,yaw=receipt['pose']
    intro=('Panda recovery. Select GRAB (direct, usually 160 ticks, contact risk near x=85) '
           'or SHIFT (push, rescan and grasp, usually 245 ticks). Avoid impacts. Finish before deadline. At x=85 prefer SHIFT. At x=125 prefer GRAB. ')
    state=f'Anchor v1: ({x*1000:.1f},{y*1000:.1f}) mm, yaw {yaw:.3f}. Remaining {remaining} ticks. '
    if values is None:
        return intro+state+'Call ->'
    lines=' '.join(f'{a}={round(v["score"]*1000)}' for a,v in values.items())
    return intro+('Read ESTIMATE utility. Higher is better. GRAB=100 SHIFT=850 -> SHIFT. '
                  'GRAB=900 SHIFT=0 -> GRAB. ')+state+'ESTIMATE: '+lines+' ->'

def ask(request,query):
    args=dict(prompt=query,n_predict=5,temperature=0,seed=2026,cache_prompt=True,
              grammar='root ::= " "? ("GRAB" | "SHIFT")')
    start=time.perf_counter();reply=request(args);ms=(time.perf_counter()-start)*1000
    tool=reply['content'].strip()
    if tool not in ('GRAB','SHIFT'):raise ValueError('invalid tool')
    return dict(prompt=query,tool=tool,ms=ms)

def policies(net,receipt,t,request):
    result={}
    for deadline in BUDGETS:
        remaining=deadline-t
        tools=receipt['allowed']
        conservative=receipt['prefer']
        if len(tools)<2:
            common=tools[0] if tools else 'STOP'
            row=dict(fixed=conservative,timed=common,value=common,raw=common,rua=common,calls=[])
        else:
            assert tools==['GRAB','SHIFT']
            values=quote(net,receipt['pose'],tools,remaining)
            choice=max(tools,key=lambda a:values[a]['score'])
            calls=[ask(request,prompt(receipt,remaining,v)) for v in (None,values)]
            row=dict(fixed=conservative,timed='GRAB' if remaining<245 else conservative,
                     value=choice,raw=calls[0]['tool'],rua=calls[1]['tool'],calls=calls,estimate=values)
        result[str(deadline)]=row
    return result
