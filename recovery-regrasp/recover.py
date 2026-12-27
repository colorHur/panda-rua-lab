"""One-shot recovery for the marked square-nut station. SI units, 20 Hz."""
import numpy as np
from scipy.spatial.transform import Rotation

def clip_norm(v, cap):
    return v*min(1.,cap/max(np.linalg.norm(v),1e-12))

def command(p,goal,yaw,grip,speed=.64):
    delta=clip_norm(19*(goal-p[:3]),speed)
    omega=np.zeros(3)
    if yaw is not None:
        target=Rotation.from_euler('xyz',[np.pi,0,yaw])
        omega=clip_norm(1.85*(target*Rotation.from_quat(p[3:7]).inv()).as_rotvec(),.21)
    return np.r_[delta,omega,float(grip)]

def routing(p,vision,proposal,pin,carried):
    """Drop-specific eligibility for both alarms, without access to contact or schedule."""
    seen=np.isfinite(vision[0])
    remote=seen and np.linalg.norm(vision[:2]-pin[:2])>.030
    carrying=remote and proposal[6]>.1 and vision[2]>.93 and abs(p[2]-vision[2])<.012
    eligible=carried and remote and proposal[6]>.1 and p[2]>.92 and p[2]-vision[2]>=.020
    return bool(carried or carrying),bool(eligible)

class Recover:
    def __init__(self,p,pin):
        self.phase='verify'
        self.pin=pin.copy()
        self.retreat=p[:3].astype(float)+[-.046,0.,0.]
        self.retreat[2]=1.024
        self.age=self.streak=0
        self.buffer=[]
        self.reason=''
        self.fix=None

    def switch(self,phase):
        self.phase=phase
        self.age=self.streak=0

    def stop(self,reason):
        self.reason=reason
        self.switch('abort')

    def step(self,p,part):
        self.age+=1
        pos=p[:3].astype(float)
        width=abs(p[7]-p[8])
        phase=self.phase
        zero=np.zeros(6)
        if phase=='verify':
            lag=0 if part is None else pos[2]-part[2]
            if lag>.060:
                self.switch('retreat')
            elif self.age>=3:
                self.switch('resume')
            return np.r_[zero,1.]
        if phase=='retreat':
            if self.age>=8 and np.linalg.norm(pos-self.retreat)<.012:
                self.switch('locate')
            elif self.age>30: self.stop('retreat timeout')
            return command(p,self.retreat,None,-1)
        if phase=='locate':
            if part is not None and abs(part[2]-.83)<.009:
                self.buffer=(self.buffer+[part.copy()])[-4:]
            else: self.buffer=[]
            if len(self.buffer)==4 and np.max(np.ptp(self.buffer,axis=0)/[.003,.003,.004,.05])<1:
                self.fix=np.median(self.buffer,axis=0)
                yaw=self.fix[3]
                self.target=self.fix[:3]-.065*np.array([np.cos(yaw),np.sin(yaw),0])
                self.target[2]=.831
                if abs(self.target[0]-.035)<.036 and self.target[1]<.13:
                    self.target[:2]-=.005*np.array([np.cos(yaw),np.sin(yaw)])
                if abs(self.target[0]-.035)<.014 and self.target[1]<.12:
                    self.stop('guard exclusion')
                else:
                    self.switch('approach')
            elif self.age>=36: self.stop('unstable or hidden part')
            return command(p,self.retreat,None,-1)
        if phase in ('approach','lower','clamp','lift'):
            goal=self.target.copy()
            yaw=self.fix[3]
            # Angle away from the end of the tooling guard during the low approach.
            if abs(self.target[0]-.035)<.036 and self.target[1]<.13:
                yaw+=(-.33 if self.target[0]<.035 else .33)
            if phase=='approach':
                goal[2]=.898
                if np.linalg.norm(goal-pos)<.004: self.switch('lower')
            elif phase=='lower':
                if np.linalg.norm(goal-pos)<.0026: self.switch('clamp')
            elif phase=='clamp':
                if self.age>=11:
                    if not .014<width<.046: self.stop('empty clamp')
                    else: self.switch('lift')
            else:
                goal[2]=1.004
                if pos[2]>.991 and part is not None:
                    if part[2]<.959: self.stop('lift not verified')
                    else: self.switch('align')
            if self.age>55: self.stop('motion timeout')
            return command(p,goal,yaw,-1 if phase in ('approach','lower') else 1,.34 if phase=='lower' else .65)
        if phase in ('align','insert'):
            if part is None:
                self.streak=0
                if self.age>70: self.stop('markers lost')
                return np.r_[zero,1.]
            delta=self.pin[:3]-part[:3]
            xy=np.linalg.norm(delta[:2])
            dz=part[2]-self.pin[2]
            yaw=Rotation.from_quat(p[3:7]).as_euler('xyz')[2]-part[3]
            if phase=='align':
                delta[2]+=.047
                ok=xy<.0032 and abs(part[3])<.055 and dz>.027
                self.streak=self.streak+1 if ok else 0
                if self.streak>=5: self.switch('insert')
                return command(p,pos+delta,yaw,1,.62)
            delta[2]=-.047-dz if xy<.005 else 0
            ok=xy<.0052 and abs(part[3])<.095 and dz<-.025
            self.streak=self.streak+1 if ok else 0
            if self.streak>=3:
                self.release=pos.copy()
                self.switch('release')
            u=command(p,pos+delta,yaw,1,1.)
            u[:2]=clip_norm(u[:2],.16)
            u[2]=np.clip(u[2],-.24,.24)
            return u
        if phase=='release':
            if self.age>=8 and width>.061: self.switch('withdraw')
            return command(p,self.release,None,-1)
        if phase=='withdraw':
            if pos[2]>.995: self.switch('clear')
            return command(p,np.r_[self.release[:2],1.03],None,-1)
        return np.r_[zero,-1.]
