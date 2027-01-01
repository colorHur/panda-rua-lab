"""7J. Protect the evidence of a past pulse while updating future calibration.

Only the sensor clock, the noisy release reading and two bias estimates enter
guard(). Run this file for a synthetic example. Use controller_class() in the
7I environment to obtain the timed subclass of policy_i.Agent.
"""
from dataclasses import dataclass
from math import hypot, isfinite


# Mirror probe_g.OPEN and sensor_h.SIGMA for the standard-library-only demo.
# Check these constants against the real modules before using the controller.
OPEN = 5
SIGMA = 4.0
RECHECK_MIN = 1 + 11  # One scheduler tick followed by settling and acquisition.
NOMINAL_AGE = OPEN + RECHECK_MIN
RELEASE_MOTION_MM = -4.0  # Same centering assumption as gate_i.features.


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class PulseStamp:
    closed: int
    returned: int
    release_mm: float


def guard(stamp, now, old, old_sd, new, new_sd):
    """Flag incompatible evidence, without claiming to identify a true reversal."""
    require(all(type(v) is int for v in (stamp.closed, stamp.returned, now))
            and stamp.closed >= 0 and stamp.returned - stamp.closed == OPEN
            and now - stamp.returned >= RECHECK_MIN, "invalid acquisition timeline")
    require(all(isfinite(x) for x in (stamp.release_mm, old, old_sd, new, new_sd))
            and old_sd > 0 and new_sd > 0, "invalid calibration")
    age = now - stamp.closed
    z = abs(new - old) / hypot(new_sd, old_sd)
    # Release contains motion. Use it as a consistency check, never as a zero reading.
    proxy = stamp.release_mm - RELEASE_MOTION_MM
    margin = abs(proxy - new) - abs(proxy - old)
    conflict = z >= 3 and margin >= SIGMA
    reason = ("delay" if age > NOMINAL_AGE else
              "inconsistent" if conflict else "compatible")
    return dict(closed=stamp.closed, returned=stamp.returned,
                reference_ends=[now - 6, now - 3, now], age=age,
                disagreement=z, release_margin_mm=margin, reason=reason)


def controller_class(base=None):
    """Load 7I only for the simulator. Tests may inject a minimal 7I double.

    TimedAgent = controller_class()
    agent = TimedAgent(arm, refs, lambda: cell.n - cell.decision)
    """
    if base is None:
        from pathlib import Path
        import sys
        directory = str(Path(__file__).resolve().parents[1] / "recovery-adaptive")
        if directory not in sys.path:
            sys.path.insert(0, directory)
        import shared_i  # Sets up the public 7H, 7G, 7F and 7E imports.
        from policy_i import Agent
        import probe_g
        import sensor_h
        require(shared_i.D == Path(directory) and OPEN == probe_g.OPEN and SIGMA == sensor_h.SIGMA,
                "unexpected 7I module or acquisition constants")
        base = Agent

    class TimedAgent(base):
        """Inherit 7I's paid measurement, mask, RTC fallback and planning objective."""

        def __init__(self, arm, refs, clock):
            require(arm in ("fixed", "adaptive"), "invalid timed arm")
            super().__init__(arm, refs)
            self.clock = clock
            self.stamp = None

        def receive(self, raw, witness):
            end = self.clock()
            require(type(end) is int and end >= OPEN and
                    (self.stamp is None or end - OPEN > self.stamp.returned), "pulse clock")
            require(len(self.signals) < 2, "pulse limit")
            super().receive(raw, witness)
            self.stamp = PulseStamp(end - OPEN, end, witness)

        def revise(self, refs):
            require(self.stamp is not None and self.latest is not None, "no pending measurement")
            now = self.clock()
            old = self.snapshot()
            candidate = self.snapshot()
            # The inherited update rebinds fields. Validate the copy before committing.
            rec = base.revise(candidate, refs)
            audit = guard(self.stamp, now, old.cal["estimate"], old.cal["sd"],
                          rec["candidate"], rec["candidate_sd"])
            protected = rec["applied"] and audit["reason"] != "compatible"
            if protected:
                candidate.signals = list(old.signals)
                if len(old.signals) == 1:
                    # Keep the historical likelihood. A future pulse uses a fresh marginal.
                    candidate.model.first = old.model.first
                    candidate.model.second = [candidate.model.unread_second] * 3
                else:
                    # Both pulses are historical. No third pulse is permitted.
                    candidate.model = old.model
            self.model, self.cal = candidate.model, candidate.cal
            self.signals, self.latest = candidate.signals, None
            self.stamp = None
            rec["timing"] = dict(audit, protected=protected, proposed_bin=rec["bin"],
                                 original_bin=old.signals[-1])
            rec["bin"] = self.signals[-1]
            return rec

    return TimedAgent


if __name__ == "__main__":
    print("合成信号演示 · 旧零偏 −8 mm，新零偏 +9 mm，标准差各 2 mm")
    for release, end in ((-12, 21), (5, 21), (5, 22)):
        check = guard(PulseStamp(4, 9, release), end, -8, 2, 9, 2)
        print(f"时龄 {check['age']} 拍  松爪读数 {release:+3d} mm  "
              f"旧估计优势 {check['release_margin_mm']:+5.1f} mm  {check['reason']}")
