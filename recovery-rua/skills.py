"""Bounded supervisor for the square-nut servo. Units: metres, radians, 20 Hz."""
import math
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'recovery-regrasp'))
from recover import Recover,command
from guarded import Guarded
from planner import TOOLS

class Anchor:
    def __init__(self):
        self.version=0
        self.pose=None
    def update(self,pose):
        self.version+=1
        self.pose=None if pose is None else np.array(pose,dtype=float,copy=True)
    def valid(self,version,current):
        return (self.version==version and self.pose is not None and current is not None
                and np.linalg.norm(current[:3]-self.pose[:3])<=.005
                and abs(current[3]-self.pose[3])<=.08)
    def text(self):
        where='invalid' if self.pose is None else '(%d,%d) mm'%tuple(np.rint(1000*self.pose[:2]))
        return f'Anchor v{self.version} {where}'

class Skills(Guarded):
    """A None planner gives the deterministic controller with identical skills."""
    def __init__(self,p,pin,planner,charge=True):
        super().__init__(p,pin)
        self.planner=planner
        self.charge=charge
        self.memory=Anchor()
        self.prior='locate'
        self.retries=0
        self.t=-1
        self.events=[]
        self.pending=None
        self.refreshes=0

    def record(self,kind,**details):
        self.events.append(dict(t=self.t,event=kind,version=self.memory.version,**details))

    def invalidate(self,reason):
        self.memory.update(None)
        self.fix=None
        self.buffer=[]
        self.record('invalidate',reason=reason)

    def plan(self,status):
        self.reason=''
        self.status=status
        self.switch('decide')
        self.pending=None
        self.record('receipt',prior=self.prior,status=status,anchor=self.memory.text())

    def rule(self):
        if self.status=='handle accessible':return 'GRAB'
        if self.status=='handle blocked, safe to move sideways':return 'SHIFT'
        if self.status=='empty clamp, grasp failed, stale pose' and self.retries<1:return 'RETRY'
        return 'STOP'

    def decide(self,p,part):
        hold=np.r_[np.zeros(6),-1.]
        if self.pending is None:
            obs=f'{self.memory.text()}. Prior action: {self.prior}. Status: {self.status} ->'
            if self.planner is None:
                tool,ms,info=self.rule(),0.,{}
            else:
                try:tool,ms,info=self.planner(obs)
                except (OSError,KeyError,ValueError,TypeError):
                    self.stop('planner error')
                    self.record('error')
                    return hold
            if not math.isfinite(ms) or ms<0:
                self.stop('invalid timing')
                return hold
            ticks=math.ceil(ms/50) if self.charge else 0
            self.record('call',prompt=obs,tool=tool,ms=ms,timing=info,ticks=ticks)
            self.pending=(tool,self.memory.version,self.t+ticks)
        tool,version,ready=self.pending
        if self.t<ready:return hold
        self.pending=None
        # A voluntary second look is legal at a blocked OR accessible anchor.
        rescan=tool=='RETRY' and self.memory.pose is not None and self.refreshes==0
        if tool not in TOOLS or (tool!='STOP' and tool!=self.rule() and not rescan):
            self.record('veto',tool=tool)
            self.stop('tool precondition')
            return hold
        if tool in ('GRAB','SHIFT') and not self.memory.valid(version,part):
            self.invalidate('part moved or missing')
            self.refreshes+=1
            if self.refreshes>1:self.stop('stale twice')
            else:self.switch('locate')
            return hold
        self.record('dispatch',tool=tool)
        self.prior=tool
        if tool=='STOP':
            self.stop('planner stop')
            return hold
        if rescan:
            self.refreshes+=1
            self.invalidate('voluntary rescan')
            self.switch('locate')
            return hold
        if tool=='GRAB':
            self.switch('approach')
        elif tool=='SHIFT':
            self.entry=self.memory.pose[:3].copy()
            self.entry[0]+=.001
            self.entry[2]=.935
            self.pushed=True
            self.invalidate('shift')
            self.switch('over')
        else:
            self.retries+=1
            self.up=np.r_[p[:2],.964]
            self.retreat=np.r_[p[0]-.046,p[1],1.024]
            self.switch('backout')
        return self.execute(p,part)

    def execute(self,p,part):
        phase=self.phase
        if phase=='backout':
            self.age+=1
            if p[2]>.937:self.switch('retreat')
            elif self.age>=36:self.stop('withdrawal timeout')
            return command(p,self.up,None,-1,.62)
        if phase in ('over','descend','push','raise'):
            return Guarded.step(self,p,part)
        u=Recover.step(self,p,part)
        if phase=='locate' and (self.phase=='approach' or self.reason=='guard exclusion'):
            self.memory.update(self.fix)
            accessible=self.phase=='approach'
            shift=not self.pushed and abs(self.fix[3])<=.22 and self.fix[1]>=.091
            self.plan('handle accessible' if accessible else
                      'handle blocked, safe to move sideways' if shift else 'no safe path remains')
        elif self.reason=='empty clamp' and not self.retries and abs(p[7]-p[8])>.046:
            self.invalidate('failed grasp')
            self.plan('empty clamp, grasp failed, stale pose')
            return np.r_[np.zeros(6),-1.]
        elif phase=='lift' and self.phase=='align':
            self.invalidate('lift verified')
        return u

    def step(self,p,part):
        self.t+=1
        if self.reason:raise RuntimeError('terminal controller')
        if self.phase=='decide':return self.decide(p,part)
        return self.execute(p,part)
