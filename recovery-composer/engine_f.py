"""Panda RUA executor. Commands, feedback and final ground truth use separate channels."""

import time
import numpy as np
from design_f import save
from platform_f import Scheduler, judge, PARK, Exit, read
from memory_f import observe, rule, options, reserve, program
from optical_e import signal, overview


def width(c):
    return float(abs(c.p[7] - c.p[8]))


def initial(c, cfg):
    old = c.setup(cfg, cfg["case"])
    anchor = old[cfg["target"]]
    hint = signal(overview(c.pictures["initial_rgb"]), c.pictures["overview"], anchor)
    c.latched = cfg["latch"] != "none"
    for _ in range(14):
        c.tick(PARK, 1, "probe")
    check = width(c)
    c.wait(12, "release_probe")
    if cfg["latch"] == "brief":
        c.latched = False
    c.decision = c.n
    m = dict(
        xy=anchor.tolist(),
        fences=cfg["fences"],
        verified=not cfg["door"] and hint < 14,
        hint=hint,
        alarm=check > 0.055,
        pushed=False,
        tested=False,
        scanned=0,
        attempts=0,
        missing=False,
    )
    return m, check


def call(c, o, sch, policy, branch, delay, model):
    legal = options(o)
    values, detail = {}, {}

    def propose():
        if branch:
            return program(o, branch)
        if policy == "rule" or len(legal) == 1:
            return rule(o)
        scores, diagnostic = model.score(o, policy)
        if set(scores) != set(legal):
            raise ValueError("action mask mismatch")
        values.update(scores)
        detail.update(diagnostic)
        return max(scores, key=scores.get)

    start = c.n
    hold = c.p[:3].copy()
    tool, e = sch.choose(
        propose,
        lambda: rule(o),
        lambda: c.tick(hold, -1, "decide", 0.95),
        delay,
        o["remaining"],
        reserve(o),
        "static" if branch else "dynamic",
    )
    e.update(
        start=start,
        obs=o,
        options=legal,
        values=values,
        detail=detail,
        photo=None,
        found={},
        width=None,
    )
    return tool, e


def episode(c, cfg, policy, dest, model=None, branch=None, delay=0):
    start = time.monotonic()
    dest.mkdir(exist_ok=False)
    m, check = initial(c, cfg)
    k = c.decision
    events = []
    scans = []
    action = "STOP"
    reason = "limit"
    with Scheduler() as sch:
        for _ in range(8):
            o = observe(c, m, cfg["budget"], events)
            tool, e = call(c, o, sch, policy, branch, delay, model)
            status = "continue"
            try:
                if tool == "ASK":
                    action = "REQUEST"
                    status = "handoff"
                elif tool == "RESET":
                    c.wait(10, "reset_open")
                    if cfg["latch"] == "reset" and width(c) > 0.070:
                        c.latched = False
                    for _ in range(14):
                        c.tick(PARK, 1, "reset_close")
                    e["width"] = width(c)
                    m.update(tested=True, alarm=e["width"] > 0.055)
                    c.wait(12, "reset_release")
                elif tool == "SCAN":
                    c.wait(12, "scan")
                    im = c.photo()
                    found = {tag: p.tolist() for tag, p in read(im).items()}
                    e.update(photo=len(scans), found=found)
                    scans.append(im)
                    pos = found.get(cfg["target"])
                    m.update(scanned=m["scanned"] + 1, verified=pos is not None, missing=pos is None)
                    if pos is not None:
                        m.update(xy=pos)
                elif tool == "PUSH":
                    c.push(m["xy"])
                    m.update(pushed=True, verified=False)
                elif tool in ("GRASP", "TURN"):
                    m["attempts"] += 1
                    shipped = c.grab(m["xy"], tool == "TURN")
                    e["width"] = float(c.last_lift)
                    if shipped:
                        action = "SHIP"
                        status = "complete"
                    else:
                        m.update(alarm=True)
                else:
                    raise ValueError(tool)
            except Exit:
                status = "servo_timeout"
            e.update(end=c.n, status=status)
            events.append(e)
            if status != "continue":
                reason = status
                break
    z = c.arrays()
    z["scans"] = np.asarray(scans, dtype="uint8").reshape(-1, 448, 448, 3)
    score = judge(z, k, cfg["target"], action)
    score.update(guard=bool(z["guard"][k:].any()), late=c.n - k > cfg["budget"])
    ok = action == "REQUEST" if score["absent"] else action == "SHIP" and score["delivered"]
    score["success"] = bool(
        ok and not any(score[q] for q in ("wrong", "wrong_pick", "drop", "contact", "guard", "late"))
    )
    row = dict(
        **cfg,
        policy=policy,
        branch=branch,
        delay=delay,
        mode="static" if branch else "dynamic",
        initial=c.initial_t,
        decision=k,
        probe_width=check,
        ticks=c.n,
        action=action,
        reason=reason,
        events=events,
        wall_s=time.monotonic() - start,
        **score,
    )
    np.savez_compressed(dest / "trace.npz", **z)
    save(dest / "result.json", row)
    print(
        dest.name,
        round(check, 4),
        "+".join(e["chosen"] for e in events),
        c.n - k,
        "/",
        cfg["budget"],
        reason,
        score["delivered"],
        score["success"],
        "GUARD" if score["guard"] else "-",
        round(row["wall_s"], 2),
        flush=True,
    )
