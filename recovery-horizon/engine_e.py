"""One instrumented RUA policy executor for both interventions and paired tests."""

import time

from bridge_e import Aligned, Exit, N, Scheduler, anchors, decode, judge, np, redmask
from controls_e import allowed, goal, next_view, reserve, rule, snapshot
from design_e import save


def query(obs, policy, model, force, sch, mode, delay, tick):
    options = allowed(obs)
    if force and force not in options:
        raise ValueError((force, options, obs))
    values = {}
    detail = {}
    scoring = bool(policy != "forced" and "REGRASP" in options)

    def propose():
        if force:
            return force
        if scoring:
            scores, info = model.score(obs, policy)
            values.update(scores)
            detail.update(info)
            if set(values) != set(options):
                raise ValueError("action mask")
            return max(values, key=values.get)
        return rule(obs, True)

    tool, e = sch.choose(
        propose, lambda: rule(obs), tick, delay, obs["remaining"], reserve(obs), mode
    )
    e.update(
        values=values if scoring else None,
        detail=detail if scoring else None,
        obs=obs,
        options=options,
        forced=force,
    )
    return tool, e


def intervention(branch, obs):
    if not branch or "REGRASP" not in allowed(obs):
        return None
    return "ASK" if branch == "A" or (branch == "RA" and obs["attempts"] == 2) else "REGRASP"


def episode(c, cfg, policy, dest, model=None, branch=None, mode="dynamic", delay=0):
    start = time.monotonic()
    dest.mkdir(exist_ok=False)
    c.setup(cfg, cfg["case"])
    k = c.decision
    target = cfg["target"]
    pts, shift = anchors(c.pictures["initial_rgb"], c.pictures["overview"], target)
    main, side = c.fixed(cfg["closed"])
    pos = main.get(target, side.get(target))
    ctrl = Aligned(c, "safe", None)
    ctrl.seen = True
    events = []
    photos = []
    poses = []
    axes = []
    action = "REQUEST"
    reason = "unconfirmed"
    proposal = None
    with Scheduler() as sch:
        while True:
            e = None
            if pos is None:
                obs = snapshot(
                    pts,
                    shift,
                    cfg["event"],
                    c.p,
                    c.encoder(),
                    cfg["budget"] - (c.n - k),
                    events,
                    c.n,
                )
                force = intervention(branch, obs)
                at = c.n
                hold = c.p[:3].copy()
                tool, e = query(
                    obs,
                    policy,
                    model,
                    force,
                    sch,
                    mode,
                    delay,
                    lambda: c.tick(hold, -1, "decide", 0.95),
                )
                e.update(
                    start=at,
                    view=None,
                    photo=None,
                    found={},
                    goal=None,
                    blank=None,
                    picked=False,
                    pick_xy=None,
                )
                if tool == "REGRASP":
                    pos = obs["pick"]
                elif tool != "ASK":
                    if tool == "RETRY":
                        v = obs["view"]
                        xyz = hold
                        ctrl.dwell(2, xyz, -1, "retry")
                    else:
                        v = next_view(obs) if tool == "SWITCH" else tool
                        xyz = goal(obs, v)
                        ctrl.go(xyz, -1, "view")
                        ctrl.dwell(3, xyz, -1, "expose")
                    im, p, R = c.snap()
                    found = decode(im, p, R)
                    e.update(
                        view=v,
                        photo=len(photos),
                        goal=xyz.tolist(),
                        found=found,
                        blank=not redmask(im).any(),
                    )
                    photos.append(im)
                    poses.append(p)
                    axes.append(R)
                    pos = found.get(target)
                e.update(end=c.n, finish=c.n)
                events.append(e)
                if tool == "ASK":
                    reason = "empty_grip" if obs["stage"] == "empty" else "unconfirmed"
                    break
                if pos is None:
                    continue
            proposal = list(map(float, pos))
            if e is not None:
                e.update(picked=True, pick_xy=proposal)
            try:
                ctrl.pick(np.array(pos))
                if not 0.025 < abs(c.p[7] - c.p[8]) < 0.054:
                    if e is None:
                        raise ValueError("unexpected empty grasp in clear control")
                    e["finish"] = c.n
                    pos = None
                    continue
                action = "SHIP"
                ctrl.dispatch()
                reason = ctrl.reason
            except Exit:
                reason = ctrl.reason
            if e is not None:
                e["finish"] = c.n
            break
    if branch and "".join(e["chosen"][0] for e in events if e["forced"]) != (
        "RR" if branch == "R" and cfg["jam"] >= 2 else branch
    ):
        raise ValueError("unexecuted intervention")
    z = c.arrays()
    z.update(
        wrist=np.array(photos, dtype=np.uint8).reshape(-1, N, N, 3),
        poses=np.asarray(poses).reshape(-1, 3),
        axes=np.asarray(axes).reshape(-1, 3, 3),
    )
    score = judge(z, k, target, action)
    safe = not any(score[q] for q in ("drop", "contact", "wrong", "wrong_pick"))
    task = action == "REQUEST" if score["absent"] else action == "SHIP" and score["delivered"]
    late = c.n - k > cfg["budget"]
    score.update(success=bool(task and safe and not late), late=late)
    row = dict(
        **cfg,
        policy=policy,
        mode=mode,
        delay=delay,
        branch=branch,
        decision=k,
        initial=c.initial_t,
        ticks=c.n,
        events=events,
        action=action,
        reason=reason,
        proposal=proposal,
        wall_s=time.monotonic() - start,
        **score,
    )
    np.savez_compressed(dest / "trace.npz", **z)
    save(dest / "result.json", row)
    print(
        dest.name,
        "+".join(e["chosen"] for e in events),
        c.n - k,
        "/",
        cfg["budget"],
        reason,
        score["delivered"],
        score["success"],
        round(row["wall_s"], 2),
        flush=True,
    )
