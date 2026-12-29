"""Budgeted tool dispatch, SI units, control step = 50 ms. No simulator inputs."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'recovery-clearance'))
from clearance import Clearance, assess, OPEN, MOVE, BLOCK
from skills import Skills

BUDGETS=(240,300,360,380,400)
STATUS={'GRAB':OPEN,'SHIFT':MOVE,'STOP':BLOCK}
HOLD=np.r_[np.zeros(6),-1.]

def receipt(pose,previous):
    if pose is None or not np.isfinite(pose).all():
        raise ValueError('expected confirmed pose')
    x,y,_,yaw=pose
    # Hard GRAB exclusion is inherited from Recover. The wider 5C band
    # is an action preference, common to the conservative baseline.
    allowed=[]
    if previous==OPEN: allowed.append('GRAB')
    if .078<=x<=.132 and .085<=y<=.137 and abs(yaw)<=.19: allowed.append('SHIFT')
    prefer={OPEN:'GRAB',MOVE:'SHIFT'}.get(assess(pose,previous,False,'route'),'STOP')
    return dict(pose=list(map(float,pose)),allowed=allowed,prefer=prefer if prefer in allowed else 'STOP')

class Branch(Clearance):
    """One deliberate first choice. Thereafter use the 5C validated continuation."""
    def __init__(self,p,pin,selector):
        super().__init__(p,pin,None)
        self.selector=selector
        self.first=None
        self.choice=None
        self.ready=None

    def step(self,p,part):
        # Charge three common hold ticks per tool, without speculative requests.
        return Skills.step(self,p,part)

    def plan(self,status):
        if self.first is None:
            self.first=receipt(self.memory.pose,status)
            Skills.plan(self,status)
        else:
            super().plan(status)
        self.ready=None

    def decide(self,p,part):
        if self.ready is None:
            if self.choice is None:
                self.choice=self.selector(self.first,self.t)
                if self.choice not in self.first['allowed']+['STOP']:
                    raise ValueError('tool unavailable')
                self.status=STATUS[self.choice]
            self.ready=self.t+3
            self.pending=(self.rule(),self.memory.version,self.ready)
            self.record('request',tool=self.rule(),ready=self.ready)
        return Skills.decide(self,p,part)
