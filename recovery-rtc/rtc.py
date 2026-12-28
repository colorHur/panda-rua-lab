"""20 Hz skill-level scheduling. Only the control thread mutates robot state."""
from dataclasses import dataclass
from pathlib import Path
import math
import sys
import time

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'recovery-rua'))
from skills import Skills, Anchor
from planner import TOOLS

PERIOD = 0.05
LIMIT = 4
HOLD = np.r_[np.zeros(6), -1.]


class ActionWindow:
    """One bounded action chunk. Cursor and control ownership never go backwards."""
    def __init__(self):
        self.epoch = self.cursor = self.dropped = 0
        self.slots = {}

    def handoff(self):
        self.epoch += 1
        self.dropped += len(self.slots)
        self.slots.clear()

    def offer(self, epoch, start, actions):
        a = np.asarray(actions, float)
        if (a.ndim != 2 or a.shape[1] != 7 or not 0 < len(a) <= 32
                or not np.isfinite(a).all() or np.max(np.abs(a)) > 1):
            raise ValueError('invalid chunk')
        for t, u in enumerate(a, start):
            if epoch != self.epoch or t < self.cursor or t in self.slots or t >= self.cursor + 32:
                self.dropped += 1
            else:
                self.slots[t] = u.copy()

    def take(self, tick):
        if tick < self.cursor:
            raise ValueError('repeated tick')
        self.cursor = tick + 1
        for t in list(self.slots):
            if t < tick:
                del self.slots[t]
                self.dropped += 1
        return self.slots.pop(tick, None)


def infer(planner, prompt, floor, start):
    tool, ms, _ = planner(prompt)
    if tool not in TOOLS or not math.isfinite(ms) or ms < 0:
        raise ValueError('invalid reply')
    if start is not None:
        time.sleep(max(0., start + floor / 1000 - time.monotonic()))
    return tool, ms, (time.monotonic() - start) * 1000 if start is not None else max(ms, floor)


@dataclass
class Ticket:
    issued: int
    start: object
    anchor: Anchor
    status: str
    prior: str
    reply: object


class Scheduled(Skills):
    """pool=None is a controlled simulation clock. Supply a pool for live use."""
    def __init__(self, p, pin, planner, mode='rtc', floor=0, pool=None):
        super().__init__(p, pin, planner)
        if mode not in ('serial', 'early', 'rtc') or not 0 <= floor <= 5000:
            raise ValueError('schedule')
        self.mode, self.floor, self.pool = mode, floor, pool
        self.ticket = None
        self.retired = []
        self.wait = ActionWindow()

    def issue(self, anchor, status):
        prompt = f'{anchor.text()}. Prior action: {self.prior}. Status: {status} ->'
        start = time.monotonic() if self.pool is not None else None
        args = self.planner, prompt, self.floor, start
        if self.pool is not None:
            reply = self.pool.submit(infer, *args)
        else:
            reply = infer(*args)
        self.ticket = Ticket(self.t, start, anchor, status, self.prior, reply)
        self.record('issue', prompt=prompt, speculative=self.phase != 'decide')

    def retire(self, why):
        job, self.ticket = self.ticket, None
        self.retired.append(job)
        self.record(why, issued=job.issued)
        self.wait.handoff()

    def finish(self):
        """Off the command path, after the last step only. Never dispatch here."""
        if self.ticket is not None:
            self.retire('terminal')
        if self.pool is not None:
            for job in self.retired:
                try:
                    tool, ms, latency = job.reply.result()
                except Exception:
                    continue
                self.record('timing', issued=job.issued, tool=tool, ms=ms, latency=latency)

    def step(self, p, part):
        if (self.mode != 'serial' and self.ticket is None and not self.reason
                and self.phase in ('retreat', 'locate') and part is not None
                and np.isfinite(part).all() and abs(part[2] - .83) < .009):
            # Evaluate the existing geometry on a tentative pose. Only the real
            # four-frame receipt can authorize motion.
            probe = Skills(p, self.pin, None)
            probe.pushed = self.pushed
            probe.switch('locate')
            probe.buffer = [part.copy() for _ in range(3)]
            probe.execute(p, part)
            probe.memory.version = self.memory.version + 1
            self.t += 1
            self.issue(probe.memory, probe.status)
            self.t -= 1
        return super().step(p, part)

    def decide(self, p, part):
        job = self.ticket
        if job is not None and (
            job.status != self.status or job.prior != self.prior
            or job.anchor.version != self.memory.version
            or (self.memory.pose is not None and
                not job.anchor.valid(self.memory.version, self.memory.pose))):
            self.retire('stale')
        if self.ticket is None:
            anchor = Anchor()
            anchor.version = self.memory.version
            anchor.pose = None if self.memory.pose is None else self.memory.pose.copy()
            self.issue(anchor, self.status)
        job = self.ticket
        age = (self.t - job.issued) * PERIOD if self.pool is None else time.monotonic() - job.start
        ready = (age * 1000 >= job.reply[2] if self.pool is None else job.reply.done())
        capped = self.mode == 'rtc'
        why = 'timeout'
        tool = None
        if ready:
            try:
                value, ms, latency = job.reply if self.pool is None else job.reply.result()
                if not capped or latency <= LIMIT * PERIOD * 1000:
                    why, tool = 'model', value
            except Exception:
                why = 'error'
        elif not capped or age < LIMIT * PERIOD:
            if not self.wait.slots:
                self.wait.cursor = self.t
                self.wait.offer(self.wait.epoch, self.t, np.tile(HOLD, (LIMIT, 1)))
            self.record('wait', issued=job.issued)
            return self.wait.take(self.t)
        self.retire(why)
        self.pending = (tool or self.rule(), self.memory.version, self.t)
        return super().decide(p, part)
