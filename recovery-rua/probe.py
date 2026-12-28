"""Optional synthetic probes. Run only against a local llama.cpp /completion service."""
import os,json
from urllib.request import Request,build_opener,ProxyHandler
from planner import Language

def completion(data):
    port=int(os.environ.get('RUA_PORT','8080'))
    headers={'Content-Type':'application/json'}
    if os.environ.get('RUA_KEY'):headers['Authorization']='Bearer '+os.environ['RUA_KEY']
    req=Request(f'http://127.0.0.1:{port}/completion',data=json.dumps(data).encode(),headers=headers)
    with build_opener(ProxyHandler({})).open(req,timeout=8) as r:return json.load(r)

if __name__=='__main__':
    llm=Language(completion)
    for obs in ['Anchor v1 (52,93) mm. Prior action: locate. Status: handle accessible ->',
                'Anchor v2 invalid. Prior action: GRAB. Status: empty clamp, grasp failed, stale pose ->',
                'Anchor v1 (103,94) mm. Prior action: locate. Status: handle blocked, safe to move sideways ->',
                'Anchor v1 (98,86) mm. Prior action: locate. Status: no safe path remains ->']:
        tool,ms,_=llm(obs)
        print(obs,tool,round(ms,1),'ms')
