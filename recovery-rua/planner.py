"""Qwen3 completion constrained to one of four tool names. No generated code execution."""
import time
TOOLS=('GRAB','SHIFT','RETRY','STOP')
SYSTEM="""Robot tool selection for nut assembly. Pick a safe tool given the receipt. GRAB grasps and inserts, SHIFT moves the part then scans, RETRY withdraws and scans again, STOP ends the attempt.
Anchor v1 (72,93) mm. Prior action: locate. Status: handle accessible -> GRAB
Anchor v1 (102,96) mm. Prior action: locate. Status: handle blocked, safe to move sideways -> SHIFT
Anchor v1 (98,80) mm. Prior action: locate. Status: no safe path remains -> STOP
Anchor v2 invalid. Prior action: GRAB. Status: empty clamp, grasp failed, stale pose -> RETRY
Anchor v3 (152,96) mm. Prior action: SHIFT. Status: handle accessible -> GRAB
Anchor v1 (134,88) mm. Prior action: locate. Status: handle accessible -> GRAB
Anchor v1 (43,98) mm. Prior action: locate. Status: handle accessible -> GRAB
"""
def payload(observation):
    prompt=SYSTEM+observation
    return dict(prompt=prompt,n_predict=5,temperature=0,seed=2026,cache_prompt=True,
                grammar='root ::= " "? ("GRAB" | "SHIFT" | "RETRY" | "STOP")')
class Language:
    def __init__(self,request):
        self.request=request
    def __call__(self,observation):
        start=time.perf_counter()
        res=self.request(payload(observation))
        tool=res['content'].strip()
        return tool,(time.perf_counter()-start)*1e3,res['timings']
