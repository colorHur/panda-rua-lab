"""7H controller. Only the sensor adapter simulates corruption. The planner sees no bias."""

import time
import numpy as np
from shared_h import D
from design_g import save
from engine_g import call, initial, width, CLOSE, OPEN, measurement
from platform_f import Scheduler, judge, PARK, Exit, read
from memory_f import observe
from sensor_h import sense, calibrate
from policy_h import controller


def metered(before, after, seed, k, offset, estimate):
    raw = measurement(before, after, seed, k)
    val = raw["delta"] + offset - estimate
    return dict(raw, delta=val, bin=int(val >= 3.0) + int(val >= 9.0))


def episode(c, spec, dest, intervene=None):
    start = time.monotonic()
    dest.mkdir(exist_ok=False)
    m, check = initial(c, spec)
    k = c.decision
    refs = sense(c.props[k - 12 : k + 1], spec["seed"], spec["zero"])
    t = time.monotonic_ns()
    cal = calibrate(spec["arm"], refs)
    model = controller(spec["arm"], cal)
    calibration_ms = (time.monotonic_ns() - t) / 1e6
    if intervene is not None:
        model = intervene(model)
    events = []
    scans = []
    signals = []
    action = "STOP"
    reason = "limit"
    with Scheduler() as sch:
        for _ in range(8):
            o = observe(c, m, spec["budget"], events)
            tool, e = call(
                c, o, list(signals), sch, "active", None, spec["delay"], model
            )
            status = "continue"
            try:
                if tool == "ASK":
                    action = "REQUEST"
                    status = "handoff"
                elif tool == "PULSE":
                    before = width(c)
                    for _ in range(CLOSE):
                        c.tick(PARK, 1, "pulse")
                    after = width(c)
                    c.wait(OPEN, "release_pulse")
                    n = len(signals)
                    e["pulse"] = metered(
                        before,
                        after,
                        spec["seed"],
                        n,
                        spec["offsets"][n],
                        cal["estimate"],
                    )
                    signals.append(e["pulse"]["bin"])
                elif tool == "RESET":
                    c.wait(10, "reset_open")
                    if spec["latch"] == "reset" and width(c) > 0.070:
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
                    pos = found.get(spec["target"])
                    m.update(
                        scanned=m["scanned"] + 1,
                        verified=pos is not None,
                        missing=pos is None,
                    )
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
    score = judge(z, k, spec["target"], action)
    score.update(guard=bool(z["guard"][k:].any()), late=c.n - k > spec["budget"])
    ok = (
        action == "REQUEST"
        if score["absent"]
        else action == "SHIP" and score["delivered"]
    )
    score["success"] = bool(
        ok
        and not any(
            score[q]
            for q in ("wrong", "wrong_pick", "drop", "contact", "guard", "late")
        )
    )
    row = dict(
        **spec,
        refs=refs,
        estimate=cal["estimate"],
        sd=cal["sd"],
        track=cal.get("track", []),
        calibration_ms=calibration_ms,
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
        spec["budget"],
        reason,
        score["delivered"],
        score["success"],
        "GUARD" if score["guard"] else "-",
        round(row["wall_s"], 2),
        flush=True,
    )
