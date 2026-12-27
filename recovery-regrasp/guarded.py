"""Second protocol: require gripper corroboration, then allow at most one lateral push."""
import numpy as np
from recover import Recover,command

def width_evidence(p):
    width=abs(float(p[7])-float(p[8]))
    return width>.033 or width<.026

class Guarded(Recover):
    def __init__(self,p,pin):
        super().__init__(p,pin)
        self.pushed=False

    def step(self,p,part):
        phase=self.phase
        if phase not in ('over','descend','push','raise'):
            u=super().step(p,part)
            if self.reason=='guard exclusion' and not self.pushed:
                if abs(self.fix[3])>.22 or self.fix[1]<.091:
                    return u
                self.reason=''
                self.pushed=True
                self.entry=self.fix[:3].copy()
                self.entry[0]+=.001
                self.entry[2]=.935
                self.switch('over')
            return u
        self.age+=1
        goal=self.entry.copy()
        speed=.78
        if phase=='over':
            nxt='descend'
        elif phase=='descend':
            goal[2]=.831
            speed=.48
            nxt='push'
        elif phase=='push':
            goal[0]+=.059
            goal[2]=.831
            speed=.34
            nxt='raise'
        else:
            goal[0]+=.059
            goal[2]=.984
            nxt='retreat'
        if np.linalg.norm(goal-p[:3])<(.006 if phase=="descend" else .005):
            if phase=='raise':
                self.retreat=np.array([.024,self.entry[1],1.017])
                self.buffer=[]
                self.fix=None
            self.switch(nxt)
        elif self.age>=45:
            self.stop('push timeout')
        return command(p,goal,0.,1.,speed)
