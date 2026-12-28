"""Step-by-step entry. One controller per episode. Import prior public modules from siblings."""
from pathlib import Path
import sys
import numpy as np
from skills import Skills
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'recovery-risk'))
from monitor import Monitor
from recover import routing
from guarded import width_evidence

class Dispatch:
    """Uses the frozen severity gate. No simulator labels, schedule or future frames."""
    def __init__(self,planner,cut=1.1500000000000001):
        self.monitor=Monitor()
        self.planner=planner
        self.cut=cut
        self.carried=False
        self.pin=None
        self.rec=None

    def step(self,p,v,estimate,proposal):
        if self.pin is None:
            if not np.isfinite(v[4:7]).all():raise ValueError('initial pin required')
            self.pin=v[4:7].copy()
        gate,score,_=self.monitor.step(p,v,estimate,proposal)
        self.carried,eligible=routing(p,v,proposal,self.pin,self.carried)
        if self.rec is None and eligible and gate and score>=self.cut and width_evidence(p):
            self.rec=Skills(p,self.pin,self.planner)
        phase=self.rec.phase if self.rec else 'policy'
        if phase in ('policy','resume'):return proposal.copy(),phase,''
        part=v[:4] if np.isfinite(v[0]) else None
        u=self.rec.step(p,part)
        return u,phase,self.rec.reason
