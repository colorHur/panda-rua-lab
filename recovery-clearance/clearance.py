"""A calibrated station-specific guard, in metres. No simulator state inputs."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'recovery-rtc'))
from rtc import Scheduled
from recover import command

OPEN = 'handle accessible'
MOVE = 'handle blocked, safe to move sideways'
BLOCK = 'no safe path remains'


def assess(pose, previous, shifted, policy):
    if pose is None or policy == 'legacy':
        return previous
    if not np.isfinite(pose).all():
        return BLOCK
    x,y,_,yaw = pose
    # Before the last 5 mm of handle adjustment. Inflate the guard by the
    # low, open hand envelope and a margin for rotation of the grasped part.
    tx,ty = x - .065*np.cos(yaw), y - .065*np.sin(yaw)
    risk = abs(tx - .035) <= .029 and ty < .119
    if not risk:
        return previous
    if policy == 'stop' or shifted:
        return BLOCK
    if abs(yaw) > .19 or not .085 <= y <= .137 or not .078 <= x <= .132:
        return BLOCK
    return MOVE


class Clearance(Scheduled):
    def __init__(self, p, pin, planner, policy='route', pool=None):
        if policy not in ('legacy','stop','fixed','route'):
            raise ValueError('policy')
        self.policy = policy
        super().__init__(p,pin,planner,'rtc',0,pool)

    def issue(self, anchor, status):
        # Apply the same constraints to tentative and confirmed receipts.
        status = assess(anchor.pose,status,self.pushed,self.policy)
        super().issue(anchor,status)

    def plan(self, status):
        new = assess(self.memory.pose,status,self.pushed,self.policy)
        self.record('screen', before=status, after=new)
        super().plan(new)

    def execute(self,p,part):
        phase = self.phase
        if self.policy != 'route' or phase not in ('over','descend','push','raise'):
            return super().execute(p,part)
        self.age += 1
        goal = self.entry.copy()
        # Push just far enough to clear the guard, allowing for travel inside
        # the nut hole before contact. Keep the closed fingers short of the peg.
        end = min(.162, max(.149, self.entry[0]+.036))
        speed = .78
        if phase == 'over':
            nxt = 'descend'
        elif phase == 'descend':
            goal[2] = .831
            speed,nxt = .48,'push'
        elif phase == 'push':
            goal[0],goal[2] = end,.831
            speed,nxt = .36,'raise'
        else:
            goal[0],goal[2] = end,.984
            nxt = 'retreat'
        if np.linalg.norm(goal-p[:3]) < (.006 if phase == 'descend' else .005):
            if phase == 'raise':
                self.retreat = np.array([.060,self.entry[1],1.017])
                self.buffer = []
                self.fix = None
            self.switch(nxt)
        elif self.age >= 45:
            self.stop('push timeout')
        return command(p,goal,0.,1.,speed)
