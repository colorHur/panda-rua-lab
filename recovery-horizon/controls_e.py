"""Policy-side memory. Exact keys, no simulation object or future observations."""

import numpy as np

ACTIONS = ("RETRY", "SWITCH", "REGRASP", "ASK")
SLOTS = ("NEAR", "FAR")
FIELDS = set(
    "stage points shift event hand tray remaining visited seen view first_age tries repeats shots aperture attempts pick".split()
)


def snapshot(points, shift, event, hand, tray, remaining, events, now):
    shots = [e for e in events if e["photo"] is not None]
    visited = [e["view"] for e in shots if e["chosen"] != "RETRY"]
    seen = set()
    for e in shots:
        for xy in e["found"].values():
            dist = np.linalg.norm(np.array(points) - xy, axis=1)
            if min(dist) < 0.023:
                seen.add(int(np.argmin(dist)))
    attempts = sum(e["picked"] for e in events)
    if attempts:
        stage = "empty"
    elif not shots:
        stage = "start"
    else:
        stage = "blind" if shots[-1]["blank"] else "miss"
    view = visited[-1] if visited else None
    return dict(
        stage=stage,
        points=[list(map(float, x)) for x in points],
        shift=float(shift),
        event=bool(event),
        hand=hand[:3].tolist(),
        tray=tray.tolist(),
        remaining=int(remaining),
        visited=visited,
        seen=sorted(seen),
        view=view,
        first_age=now - shots[0]["end"] if shots else 0,
        tries=sum(e["view"] == view for e in shots),
        repeats=len(shots) - len(visited),
        shots=len(shots),
        aperture=float(abs(hand[7] - hand[8])),
        attempts=attempts,
        pick=events[-1]["pick_xy"] if attempts else None,
    )


def next_view(o):
    free = [
        v
        for i, v in enumerate(SLOTS[: len(o["points"])])
        if i not in o["seen"] and v not in o["visited"]
    ]
    if not free:
        return None
    if (
        o["stage"] == "start"
        and len(free) == 2
        and o["shift"] < 14
        and abs(o["points"][0][1] - o["points"][1][1]) < 0.235
    ):
        return "WIDE"
    prefer = "FAR" if o["event"] and o["shift"] < 14 else "NEAR"
    return prefer if prefer in free else free[0]


def goal(o, v):
    p = np.asarray(o["points"])
    center = p.mean(axis=0) if v == "WIDE" else p[SLOTS.index(v)]
    return np.r_[center - [0.077, 0], 1.045 if v == "WIDE" else 0.953]


def allowed(o):
    if set(o) != FIELDS or not 1 <= len(o["points"]) <= 2:
        raise ValueError("invalid memory")
    if o["stage"] == "start":
        return [next_view(o)]
    if o["stage"] == "empty":
        return ["REGRASP", "ASK"] if o["attempts"] in (1, 2) and o["pick"] is not None else ["ASK"]
    if o["shots"] >= 7:
        return ["ASK"]
    options = []
    if o["stage"] == "blind" and o["tries"] <= 3:
        options.append("RETRY")
    if next_view(o):
        options.append("SWITCH")
    return options + ["ASK"]


def rule(o, patient=False):
    options = allowed(o)
    if o["stage"] == "start":
        return options[0]
    if "REGRASP" in options:
        return "REGRASP"
    if "RETRY" in options and (patient or o["repeats"] == 0):
        return "RETRY"
    return "SWITCH" if "SWITCH" in options else "ASK"


def reserve(o):
    if o["stage"] == "start":
        return int(
            round(
                158
                + 75 * np.linalg.norm(goal(o, next_view(o)) - o["hand"])
                + 6 * (next_view(o) == "WIDE")
            )
        )
    if o["stage"] == "empty":
        return 138
    return 146 + (7 if o["view"] == "WIDE" else 0)
