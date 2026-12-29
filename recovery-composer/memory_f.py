"""Policy firewall, calibrated clearance test and fixed recovery programs."""

ACTIONS = ("SCAN", "RESET", "PUSH", "GRASP", "TURN", "ASK")
KEYS = set(
    "xy fences hand tray remaining verified alarm pushed tested scanned attempts missing hint history".split()
)


def zone(xy, fences):
    x, y = xy
    cross = back = False
    for l, r, b, t in fences:
        if l - 0.014 < x < r + 0.014 and y - 0.061 < t and y + 0.061 > b:
            cross = True
        if b - 0.014 < y < t + 0.014 and x - 0.066 < r and x + 0.066 > l:
            back = True
    return "corner" if cross and back else "rail" if cross else "free"


def observe(c, memory, budget, events):
    return dict(
        **memory,
        hand=c.p.tolist(),
        tray=c.encoder().tolist(),
        remaining=budget - (c.n - c.decision),
        history=[e["chosen"] for e in events],
    )


def options(o):
    if set(o) != KEYS:
        raise ValueError("unexpected policy input")
    if o["missing"] or o["attempts"] >= 2 or (o["tested"] and o["alarm"]) or len(o["history"]) >= 7:
        return ["ASK"]
    actions = []
    if o["alarm"] and not o["tested"]:
        actions.append("RESET")
    if not o["verified"]:
        actions.append("SCAN")
    elif o["attempts"] == 0 or not o["alarm"]:
        z = zone(o["xy"], o["fences"])
        if z == "free":
            actions.append("GRASP")
        if z != "corner":
            actions.append("TURN")
        if not o["pushed"] and not o["alarm"] and z != "free":
            actions.append("PUSH")
    return actions + ["ASK"]


def program(o, name):
    a = options(o)
    if name == "stop":
        return "ASK"
    if name == "alternate":
        if "GRASP" in a and (o["alarm"] or o["pushed"]):
            return "GRASP"
        return next(t for t in ["SCAN", "PUSH", "TURN", "GRASP", "RESET", "ASK"] if t in a)
    if name == "care":
        return a[0]
    raise ValueError(name)


def rule(o):
    a = options(o)
    if len(a) == 1:
        return "ASK"
    z = zone(o["xy"], o["fences"])
    # Budget-aware conservative sequence. Skip reset for a last-chance unverified transient.
    minimum = 144 if not o["verified"] else {"free": 144, "rail": 165, "corner": 273}[z]
    if not o["verified"]:
        minimum += 10
    if o["remaining"] < minimum:
        return "ASK"
    if "RESET" in a and o["remaining"] < minimum + 37 and len(a) > 2:
        return a[1]
    return a[0]


def reserve(o):
    return (
        145
        if not o["verified"]
        else {"free": 150, "rail": 175, "corner": 298}[zone(o["xy"], o["fences"])]
    ) + int(o["alarm"]) * 37
