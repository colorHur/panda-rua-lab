"""One causal, compact representation shared by the online actor and offline learner."""
from dataclasses import dataclass
import hashlib
import math
from .common import require
from pathlib import Path
import sys

# Use the exact observation filter and geometry of the published controller.
# Resolve from this file so a run does not depend on the caller's directory.
# shared_g temporarily prepends older experiment folders. Restore the order
# so their report.py cannot shadow the 7J report during unittest discovery.
_previous = sys.path.copy()
try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "recovery-belief"))
    from probe_g import allowed, sanitize
    from memory_f import zone, KEYS
finally:
    sys.path[:] = _previous
    del _previous

TOOLS = ("SCAN","RESET","PULSE","RECHECK","PUSH","GRASP","TURN","ASK")
LETTERS = "ABCDEFGH"
CODES = dict(zip(TOOLS,LETTERS,strict=True))
INTRO = ("Panda robot sorting. Pick one allowed skill to deliver safely before time runs out.\n"
         "A scan B reset C probe D recalibrate E push F grasp G turn H ask\n")


def legal(memory, bins):
    require(set(memory)==KEYS-{"hand"}, "unexpected policy fields")
    obs = sanitize(dict(memory,hand=[]),list(bins))
    names = allowed(obs,list(bins),"active")
    if len(names)>1 and obs["history"][-1:]==["PULSE"]:
        names.insert(-1,"RECHECK")
    return tuple(names)


def finite(xs):
    require(all(isinstance(x,(int,float)) and math.isfinite(x) for x in xs),"nonfinite input")


@dataclass(frozen=True)
class State:
    text: str
    choices: tuple
    signals: tuple
    stage: str

    @property
    def signature(self):
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    @property
    def mask(self):
        return [t in self.choices for t in TOOLS]


def encode_state(memory, signals, estimate, pulses, revisions):
    """Deliberately no target, arm, seed, outcome, teacher score or simulation clock callback."""
    choices = legal(memory,signals)
    hist = memory["history"]
    require(len(hist)<=7 and all(t in TOOLS for t in hist),"history")
    require(len(pulses)==len(signals) and len(revisions)==hist.count("RECHECK"),"stale evidence")
    x,y = memory["xy"]
    ty,vy = memory["tray"]
    finite([x,y,ty,vy,memory["remaining"],estimate,memory["hint"]])
    z = zone(memory["xy"], memory["fences"])
    flags = [k for k in ("verified","alarm","tested","pushed","missing") if memory[k]]
    floor = {"free":144,"rail":165,"corner":273}[z] if memory["verified"] else 154
    slack = memory["remaining"]-floor
    phase = ("over" if slack<0 else "urgent" if slack<12 else "tight" if slack<37 else "ample")
    # Quantize public distances in mm. History and the bins keep the order of observations.
    body = (f"Ticks {memory['remaining']} {phase} slack {slack}. {z} {' '.join(flags) or 'unverified'}.\n"
            f"Slot {round(x*1000)} {round(y*1000)} tray {round(ty*1000)} speed {round(vy*1000)}. "
            f"Hint {round(memory['hint'],2)}. Offset {round(estimate)}.\n"
            f"Past {' '.join(CODES[t] for t in hist) or 'none'}.")
    for bin_id,(delta,witness,old) in zip(signals,pulses,strict=True):
        finite([delta,witness,old])
        body += f" Probe {bin_id} delta {round(delta)} release {round(witness-old)}."
    for applied,protected in revisions:
        body += " Recheck "+("protected" if protected else "updated" if applied else "ignored")+"."
    body += "\nAllowed "+" ".join(CODES[t] for t in choices)+". Next letter\n"
    stage = "forced" if len(choices)==1 else hist[-1] if hist else "start"
    return State(INTRO+body,choices,tuple(signals),stage)


def from_sample(sample):
    p = sample["input"]
    pulses, revisions = [], []
    est = p["initial_calibration"]["estimate_mm"]
    for item in p["receipts"]:
        if item["tool"]=="PULSE":
            pulses.append((item["delta_mm"],item["witness_mm"],item["estimate_mm"]))
        elif item["tool"]=="RECHECK":
            est = item["estimate_mm"]
            revisions.append((item["applied"],item["protected"]))
    state = encode_state(p["memory"],p["signals"],est,pulses,revisions)
    require(state.choices==tuple(p["legal_tools"]),"action mask mismatch")
    return state


def pick(logits, choices):
    finite(logits)
    require(len(logits)==len(TOOLS) and len(set(choices))==len(choices)>0 and
            set(choices)<=set(TOOLS), "tool selection")
    return TOOLS[max((i for i,name in enumerate(TOOLS) if name in choices),key=logits.__getitem__)]
