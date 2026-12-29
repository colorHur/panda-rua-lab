"""Offline validation of 7F Panda trajectories. No environment construction or simulator calls."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ITEMS = "RGBY"
PARK = np.array([-0.207, 0.0, 1.035])
DT_NS = 50_000_000


def check(condition, name):
    if not condition:
        raise ValueError(name)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def same(a, b, label):
    """JSON identity includes value types and rejects unadvertised observation fields."""
    check(type(a) is type(b), label + " type")
    if isinstance(b, dict):
        check(set(a) == set(b), label + " fields")
        for name in b:
            same(a[name], b[name], label + "." + name)
    elif isinstance(b, list):
        check(len(a) == len(b), label + " length")
        for x, y in zip(a, b):
            same(x, y, label)
    else:
        check(a == b, label + " value")


def digest(a):
    # Do not let the storage width of a future string change the prefix fingerprint.
    payload = (
        json.dumps(a.tolist()).encode()
        if a.dtype.kind in "US"
        else a.dtype.str.encode() + str(a.shape).encode() + a.tobytes()
    )
    return hashlib.sha256(payload).hexdigest()


def prefix(x, at, photos):
    """State at t is known, command at t and later sensor receipts are not."""
    fields = {k: digest(x[k][: at + 1]) for k in ("states", "proprio", "enc")}
    for k in ("actions", "requested", "phases", "hits", "touches", "guard", "pads", "yaw"):
        fields[k] = digest(x[k][:at])
    for k in ("initial_rgb", "overview", "external"):
        fields[k] = digest(x[k])
    fields["scans"] = digest(x["scans"][:photos])
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def truth(row, x):
    """Reconstruct terminal and historical faults independently from the evaluator."""
    k = row["decision"]
    states, hand = x["states"][k:], x["proprio"][k:]
    idx = ITEMS.index(row["target"])
    xyz = states[:, 10:38].reshape(-1, 4, 7)[:, :, :3]
    other = np.arange(4) != idx
    relative = xyz.copy()
    relative[:, :, 0] -= 0.123
    relative[:, :, 1] -= states[:, 38, None]
    height = xyz[:, :, 2]
    aboard = (np.linalg.norm(relative[:, :, :2], axis=-1) < 0.033) & (abs(height - 0.8385) < 0.006)
    opened = abs(hand[:, 7] - hand[:, 8]) > 0.055
    foul = aboard[:, other] & opened[:, None]
    wrong = len(foul) >= 5 and bool(
        np.lib.stride_tricks.sliding_window_view(foul, 5, axis=0).all(-1).any()
    )
    wrong_pick = bool((height[:, other] > 0.89).any())
    drop = bool(((height[:-2] > 0.87) & (height[:-2] - height[2:] > 0.041)).any())
    contact = bool(x["hits"][k:].any())
    guard = bool(x["guard"][k:].any())
    late = len(states) - 1 > row["budget"]
    absent = bool(abs(xyz[0, idx, 1]) > 0.245)
    delivered = bool(
        len(states) >= 5
        and aboard[-5:, idx].all()
        and opened[-1]
        and hand[-1, 2] > 1.0
        and np.ptp(relative[-5:, idx], axis=0).max() < 0.003
        and np.linalg.norm(xyz[-5:, other, :2] - xyz[0, other, :2], axis=-1).max() < 0.018
        and np.max(abs(height[-5:, other] - 0.8205)) < 0.005
    )
    safe = not (wrong or wrong_pick or drop or contact or guard or late)
    task = row["action"] == "REQUEST" if absent else row["action"] == "SHIP" and delivered
    return dict(
        wrong=wrong,
        wrong_pick=wrong_pick,
        drop=drop,
        contact=contact,
        guard=guard,
        delivered=delivered,
        absent=absent,
        late=late,
        success=bool(safe and task),
    )


def hand_residuals(s, p):
    """Approximate tool pose from Panda joints. The logged TCP precedes two 2 ms substeps."""
    from scipy.spatial.transform import Rotation

    q = s[:, 1:8].copy()
    q[1:] -= 0.004 * s[1:, 39:46]
    links = (
        (0, 0, 0.333),
        (0, 0, 0),
        (0, -0.316, 0),
        (0.0825, 0, 0),
        (-0.0825, 0.384, 0),
        (0, 0, 0),
        (0.088, 0, 0),
    )
    origin = np.tile([-0.56, 0.0, 0.912], (len(q), 1))
    axes = np.broadcast_to(np.eye(3), (len(q), 3, 3))
    for phi, offset, turns in zip(q.T, links, (0, -1, 1, 1, -1, 1, 1)):
        origin += axes @ offset
        angles = np.column_stack((np.full(len(q), turns * np.pi / 2), phi))
        axes = axes @ Rotation.from_euler("XZ", angles).as_matrix()
    axes = axes @ Rotation.from_quat([0.0, 0.0, -0.382911, 0.923785]).as_matrix()
    origin += axes @ [0.0, 0.0, 0.2035]
    delta = np.linalg.norm(p[:, :3] - origin, axis=1).max()
    angular = np.max(abs(axes - Rotation.from_quat(p[:, 3:7]).as_matrix()))
    return float(delta), float(angular)


def sensors(r, x):
    n, k = r["ticks"], r["decision"]
    check(type(n) is int and type(k) is int and 0 < k < n, "horizon")
    shapes = dict(
        states=(n + 1, 73),
        proprio=(n + 1, 9),
        enc=(n + 1, 2),
        actions=(n, 7),
        requested=(n, 7),
        yaw=(n,),
        touches=(n,),
        phases=(n,),
        hits=(n, 3),
        guard=(n, 25),
        pads=(n, 25),
        external=(1000, 12),
    )
    for name, shape in shapes.items():
        a = x[name]
        check(a.shape == shape, name + " shape")
        if name in ("touches", "phases"):
            check(a.dtype.kind == "U", name + " type")
        else:
            check(a.dtype.kind in "iuf" and np.isfinite(a).all(), name + " invalid values")
    for name in ("guard", "pads", "hits"):
        limit = 25 if name == "hits" else 1
        check(
            x[name].dtype.kind in "iu" and x[name].min() >= 0 and x[name].max() <= limit,
            name + " substep range",
        )
    for name in ("actions", "requested"):
        check(np.abs(x[name]).max() <= 1.0, name + " actuator range")
    s, p = x["states"], x["proprio"]
    check(np.allclose(np.diff(s[:, 0]), 0.05, rtol=0, atol=1.0e-10), "20 Hz clock")
    check(np.array_equal(x["enc"], s[:, [38, 72]]), "encoder clock")
    check(
        (s[0, 38], s[0, -1]) == (r["start"], r["speed"]) and not s[0, 39:-1].any(),
        "initial velocity or tray",
    )
    fingers = s[:, 8:10].copy()
    fingers[1:] -= 0.002 * s[1:, 46:48]
    check(np.allclose(fingers, p[:, 7:9], atol=1.0e-12, rtol=0.0), "finger sample clock")
    check(np.max(abs(np.linalg.norm(p[:, 3:7], axis=1) - 1)) < 1.0e-6, "hand quaternion")
    delta, angular = hand_residuals(s, p)
    check(delta < 0.001 and angular < 0.01, "TCP inconsistent with joints")
    for tags, pad, impact in zip(x["touches"], x["pads"], x["hits"][:, 0]):
        check(set(tags) <= set(ITEMS) and "".join(sorted(set(tags))) == tags, "touch identity")
        check(bool(pad.any()) == (r["target"] in tags), "pad receipt")
        check(impact or not set(tags) - {r["target"]}, "off-target contact")
    return dict(
        max_tcp_residual_mm=1000 * delta,
        max_tcp_rotation_residual=angular,
        max_finger_lag_mm=float(np.max(abs(p[:, 7:9] - s[:, 8:10])) * 1000),
        predecision_contact=bool(x["hits"][:k].any()),
        predecision_guard=bool(x["guard"][:k].any()),
    )


def restock(r, x):
    s, a = x["states"], r["initial"]
    k = a + 48
    check(a > 0 and r["decision"] == k + 26, "restock timing")
    rng = np.random.default_rng(r["seed"])
    rack = np.asarray(r["rack"])
    check(
        rack.shape == (4, 2) and sorted(r["layout"]) == sorted(ITEMS) and r["target"] in ("R", "G"),
        "rack or order",
    )
    for i, name in enumerate(ITEMS):
        xy = rack[r["layout"].index(name)] + rng.uniform(-0.005, 0.005, 2)
        yaw = rng.uniform(-0.05, 0.05)
        pose = np.r_[xy, 0.821, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        check(np.array_equal(s[0, 10 + 7 * i : 17 + 7 * i], pose), "seed to initial pose")
    xy = s[a, 10:38].reshape(4, 7)[:, :2]
    dest = xy.copy()
    idx = ITEMS.index(r["target"])
    heights = {}
    if r["case"] == "hidden":
        dest[:2] = xy[[1, 0]]
        heights = {0: 0.087, 1: 0.174}
    elif r["case"] == "stockout":
        dest[idx] = [-0.053, 0.298 * np.sign(xy[idx, 1])]
        heights = {idx: 0.099}
    elif r["case"] == "shift":
        dest[idx, 0] += 0.052
        heights = {idx: 0.087}
    else:
        check(r["case"] == "steady", "unrecognized loader program")
    t = (np.arange(40) + 0.96) / 40

    def smooth(t):
        z = np.clip(t, 0.0, 1.0)
        return z * z * (3 - 2 * z)

    alpha = smooth((t - 0.23) / 0.52)[:, None]
    error = 0.0
    for i in range(2):
        f = x["external"][:, 6 * i : 6 * i + 6]
        check(
            not f[:, 3:].any() and bool(f[:, :3].any()) == (i in heights), "unexpected applied force"
        )
        if i in heights:
            # Only the final substep of each tick has a matching archived position and velocity.
            target = np.column_stack(
                (
                    xy[i] * (1 - alpha) + dest[i] * alpha,
                    0.8205 + heights[i] * (smooth(t / 0.22) - smooth((t - 0.76) / 0.23)),
                )
            )
            pos, vel = (
                s[a + 1 : a + 41, 10 + 7 * i : 13 + 7 * i],
                s[a + 1 : a + 41, 48 + 6 * i : 51 + 6 * i],
            )
            force = 0.0709209 * (85**2 * (target - pos) - 155 * vel + [0.0, 0.0, 9.81])
            error = max(error, float(np.max(abs(f[24::25, :3] - force))))
    check(error < 1.0e-11, "force clock")
    deviation = np.linalg.norm(s[k, 10:38].reshape(4, 7)[:, :2] - dest, axis=1).max()
    check(deviation < 0.018, "restock outcome")
    return dict(max_force_error=error, max_loader_error_mm=float(1000 * deviation))


def servo(proprio, goals, yaw, grip, caps):
    """Vectorized independent Cartesian and gripper command reconstruction."""
    from scipy.spatial.transform import Rotation

    xyz = 19 * (goals - proprio[:, :3])
    target = Rotation.from_euler(
        "xyz", np.column_stack((np.full(len(yaw), np.pi), np.zeros(len(yaw)), yaw))
    )
    omega = 1.85 * (target * Rotation.from_quat(proprio[:, 3:7]).inv()).as_rotvec()
    for v, limit in ((xyz, caps), (omega, 0.21)):
        v *= np.minimum(1.0, limit / np.maximum(np.linalg.norm(v, axis=1), 1.0e-12))[:, None]
    return np.column_stack((xyz, omega, grip))


class MotionTimeout(Exception):
    pass


class Motion:
    """Play back skill boundaries from observed stopping conditions, without stepping physics."""

    def __init__(self, x):
        self.x = x
        self.t = 0
        self.n = len(x["actions"])
        self.goals = np.empty((self.n, 3))
        self.caps = np.empty(self.n)
        self.angles = np.zeros(self.n)
        self.grip = np.zeros(self.n)
        self.latched = False
        self.block = np.zeros(self.n, bool)
        self.yaw = 0.0

    def issue(self, phase, goal, count=1, grip=-1.0, cap=0.95):
        end = self.t + count
        check(
            0 < count and end <= self.n and np.all(self.x["phases"][self.t : end] == phase),
            f"unexpected phase or duration at {self.t}, expected {phase}",
        )
        self.goals[self.t : end] = goal
        self.caps[self.t : end] = cap
        self.angles[self.t : end] = self.yaw
        self.grip[self.t : end] = grip
        self.block[self.t : end] = self.latched and grip > 0
        self.t = end

    def step_to(self, phase, goal, grip=-1.0, cap=0.95, tol=0.006, dwell=None):
        for _ in range(dwell or 64):
            if goal is None:
                y, v = self.x["enc"][self.t]
                point = np.array(
                    [0.123, y + 0.12 * v, 0.847 if phase in ("place", "release") else 0.949]
                )
            else:
                point = goal
            self.issue(phase, point, grip=grip, cap=cap)
            if dwell:
                continue
            if phase == "place":
                point[1] = self.x["enc"][self.t, 0]
            if np.linalg.norm(self.x["proprio"][self.t, :3] - point) < tol:
                return
        if not dwell:
            raise MotionTimeout(phase)

    def setup(self, r):
        self.step_to("park", PARK)
        check(self.t == r["initial"], "wrong initial exposure time")
        self.issue("restock", PARK, 40)
        self.issue("settle", PARK, 8)
        self.latched = r["latch"] != "none"
        self.issue("probe", PARK, 14, 1.0, 0.83)
        width = self.width()
        self.issue("release_probe", PARK, 12)
        self.latched = r["latch"] in ("reset", "hard")
        check(self.t == r["decision"], "wrong decision time")
        return width

    def width(self):
        return float(abs(self.x["proprio"][self.t, 7] - self.x["proprio"][self.t, 8]))

    def reset(self, r):
        self.issue("reset_open", PARK, 10)
        if r["latch"] == "reset" and self.width() > 0.070:
            self.latched = False
        self.issue("reset_close", PARK, 14, 1.0, 0.83)
        width = self.width()
        self.issue("reset_release", PARK, 12)
        return width

    def park(self):
        self.yaw = 0.0
        self.step_to("park", PARK)
        self.issue("still", PARK, 4)

    def push(self, xy):
        self.yaw = 0.0
        behind = np.array([xy[0] - 0.036, xy[1], 0.95])
        self.step_to("push_over", behind, 1.0)
        self.issue("push_close", behind, 5, 1.0)
        self.step_to("push_lower", np.r_[behind[:2], 0.821], 1.0, 0.46, 0.003)
        end = np.array([xy[0] + 0.024, xy[1], 0.821])
        self.step_to("push", end, 1.0, 0.25, 0.003)
        self.step_to("push_lift", np.r_[end[:2], 0.951], 1.0, 0.72)
        self.park()

    def grab(self, xy, turn):
        high, low = np.r_[xy, 0.949], np.r_[xy, 0.826]
        if turn:
            self.yaw = -np.pi / 2 if xy[1] > 0 else np.pi / 2
            self.step_to("orient", high)
            self.issue("align", high, 18)
        self.step_to("approach", high)
        self.step_to("lower", low, cap=0.57, tol=0.003)
        self.issue("grasp", low, 12, 1.0)
        self.step_to("lift", high, 1.0, 0.8)
        self.lift_width = self.width()
        if not 0.025 < self.lift_width < 0.054:
            self.park()
            return False
        self.step_to("carry", None, 1.0, 0.82)
        self.step_to("place", None, 1.0, 0.55, 0.0035)
        self.step_to("release", None, dwell=10)
        self.step_to("retreat", None)
        self.step_to("clear_deck", np.array([0.003, 0.0, 1.034]))
        return True

    def verify(self):
        check(self.t == self.n, "unattributed motion after final tool")
        check(np.array_equal(self.x["yaw"], self.angles), "unattributed wrist rotation")
        request = servo(self.x["proprio"][:-1], self.goals, self.angles, self.grip, self.caps)
        sent = request.copy()
        sent[self.block, 6] = -1.0
        errors = {}
        for name, expected in (("requested", request), ("actions", sent)):
            delta = np.abs(self.x[name] - expected)
            t, j = np.unravel_index(np.argmax(delta), delta.shape)
            check(delta[t, j] < 1.0e-12, f"{name} at step {t} channel {j}")
            errors["max_" + name + "_error"] = float(delta.max())
        changed = np.any(self.x["requested"] != self.x["actions"], axis=1)
        check(
            np.array_equal(changed, self.block),
            "unexpected change between requested and sent commands",
        )
        return dict(**errors, inhibited_steps=int(changed.sum()))


def clock(e, row, seq, reserve, previous):
    """Reconcile timing with the control boundaries and the actual worker publication."""
    static = row["mode"] == "static"
    remaining = row["budget"] - (e["start"] - row["decision"])
    prior = previous["timeout"] if previous else False
    cap = 4 if static else (1 if prior else max(1, min(4, remaining - reserve - 1)))
    fields = dict(
        generation=seq,
        mode=row["mode"],
        delay_ms=row["delay"],
        reserve=reserve,
        remaining=remaining,
        previous_timeout=prior,
        limit=cap,
        guard_ticks=1,
        slack_ticks=remaining - reserve - 1,
    )
    for key, expected in fields.items():
        same(e[key], expected, "clock." + key)
    start, deadline, poll, end, worker, pred, publish = (
        e[k + "_ns"]
        for k in (
            "request",
            "deadline",
            "decision",
            "return",
            "worker_start",
            "predict_end",
            "worker_end",
        )
    )
    check(start <= worker <= pred <= publish and start <= poll <= end, "invalid time order")
    if previous:
        check(
            previous["return_ns"] <= start and previous["control_thread"] == e["control_thread"],
            "overlapping requests or changed control thread",
        )
    check(
        e["control_thread"] != e["worker_thread"] and deadline == start + cap * DT_NS,
        "RTC deadline or worker",
    )
    check(publish - pred >= row["delay"] * 1.0e6 - 2000, "injected delay")
    timeout = publish > deadline or publish > poll
    check(
        e["error"] is None
        and e["expired"] is (publish > deadline)
        and e["timeout"] is timeout
        and (not timeout or poll >= deadline)
        and e["discarded"] is timeout
        and e["fallback"] is timeout
        and e["reason"] == ("timeout" if timeout else "model"),
        "RTC fallback",
    )
    check(not static or (not timeout and e["ticks"] == 1), "unexecuted training schedule")
    for name, duration in dict(
        predict=pred - worker,
        latency=publish - start,
        wait=poll - start,
        total=end - start,
        fallback=(end - poll if timeout else 0),
    ).items():
        check(e[name + "_ms"] == duration / 1.0e6, "duration " + name)
    n, times = e["ticks"], e["tick_ns"]
    check(
        type(n) is int
        and 1 <= n <= cap
        and len(times) == len(e["tick_cost_ms"]) == n
        and len(e["tick_intervals_ms"]) == n - 1
        and poll >= start + n * DT_NS - 2000,
        "park timing",
    )
    for i, t in enumerate(times):
        stop = times[i + 1] if i + 1 < n else poll
        check(
            t >= start + i * DT_NS - 2000 and 0 <= e["tick_cost_ms"][i] <= (stop - t) / 1.0e6,
            "park interval",
        )
        if i:
            check(e["tick_intervals_ms"][i - 1] == (t - times[i - 1]) / 1.0e6, "park tick")


def geometry(o):
    x, y = o["xy"]
    along_y = any(
        left - 0.014 < x < right + 0.014 and y - 0.061 < top and y + 0.061 > bottom
        for left, right, bottom, top in o["fences"]
    )
    along_x = any(
        bottom - 0.014 < y < top + 0.014 and x - 0.066 < right and x + 0.066 > left
        for left, right, bottom, top in o["fences"]
    )
    return ("corner" if along_x else "rail") if along_y else "free"


def options(o):
    if o["missing"] or o["attempts"] >= 2 or (o["tested"] and o["alarm"]) or len(o["history"]) >= 7:
        return ["ASK"]
    choices = ["RESET"] if o["alarm"] and not o["tested"] else []
    if not o["verified"]:
        choices.append("SCAN")
    elif not o["attempts"] or not o["alarm"]:
        zone = geometry(o)
        if zone == "free":
            choices.append("GRASP")
        if zone != "corner":
            choices.append("TURN")
        if zone != "free" and not o["alarm"] and not o["pushed"]:
            choices.append("PUSH")
    return choices + ["ASK"]


def rule(o):
    choices = options(o)
    if len(choices) == 1:
        return "ASK"
    minimum = 154 if not o["verified"] else {"free": 144, "rail": 165, "corner": 273}[geometry(o)]
    if o["remaining"] < minimum:
        return "ASK"
    skip = "RESET" in choices and len(choices) > 2 and o["remaining"] < minimum + 37
    return choices[int(skip)]


def reserve(o):
    return (
        145 if not o["verified"] else {"free": 150, "rail": 175, "corner": 298}[geometry(o)]
    ) + 37 * o["alarm"]


def fixed(o, policy):
    if policy == "rule":
        return rule(o)
    if policy == "stop":
        return "ASK"
    legal = options(o)
    if policy == "care":
        return legal[0]
    check(policy == "alternate", "unknown intervention")
    if "GRASP" in legal and (o["alarm"] or o["pushed"]):
        return "GRASP"
    return next(k for k in ("SCAN", "PUSH", "TURN", "GRASP", "RESET", "ASK") if k in legal)


def images(x, r):
    for name, shape in dict(
        initial_rgb=(448, 448, 3),
        overview=(56, 56),
        patch=(0,),
        full=(0,),
        side=(0,),
        scans=(sum(e["chosen"] == "SCAN" for e in r["events"]), 448, 448, 3),
    ).items():
        check(x[name].shape == shape and x[name].dtype == np.uint8, "camera shape " + name)
    check(np.isin(x["overview"], (0, 255)).all(), "invalid coarse mask")


def identify(image):
    """Decode the nominal 448px overhead camera, independently of the executor."""
    import cv2

    r, g, b = np.moveaxis(image.astype(np.int16), -1, 0)
    mask = ((r > 150) & (r > np.maximum(g, b) * 2)).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    scale = (1.58 - 0.8408) * 2 * np.tan(np.deg2rad(17)) / 448
    found = {}
    for u, v, w, h, count in stats[1:]:
        if not (29 < w < 62 and 29 < h < 66 and 580 < count < 3000):
            continue
        i, j = v + h // 2, u + w // 2
        xy = np.array([j - 224, 224 - i]) * scale
        if not (-0.19 < xy[0] < 0.045 and abs(xy[1]) < 0.2):
            continue
        color = np.median(image[i - 5 : i + 6, j - 5 : j + 6], axis=(0, 1))
        tag = "R" if max(color) < 105 else "G" if min(color) > 195 else None
        if tag:
            if tag in found:
                return {}
            found[tag] = xy.tolist()
    return found


def movement(first, coarse, anchor):
    """Recover the quantized occupancy shift from the two exposure receipts."""
    import cv2

    r, g, b = np.moveaxis(first.astype(np.int16), -1, 0)
    red = ((r > 150) & (r > np.maximum(g, b) * 2)).astype(np.uint8)
    contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(red, contours, -1, 1, -1)
    old = (cv2.resize(red.astype("float32"), (56, 56), interpolation=cv2.INTER_AREA) > 0.5).astype(
        "uint8"
    )
    scale = (1.58 - 0.8408) * 2 * np.tan(np.deg2rad(17)) / 56
    points = []
    for image in (old, coarse):
        _, _, stats, centers = cv2.connectedComponentsWithStats(image)
        xy = [(c - 27.5) * [scale, -scale] for s, c in zip(stats[1:], centers[1:]) if 11 < s[4] < 65]
        if not xy:
            return 120.0
        points.append(min(xy, key=lambda v: np.linalg.norm(v - anchor)))
    return float(min(120, 10 * round(np.linalg.norm(points[0] - points[1]) * 1000 / 10)))


def query(row, obs, event, model):
    """Only the reconstructed, bounded public memory reaches the frozen scorer."""
    same(event["obs"], obs, "public memory")
    legal = options(obs)
    same(event["options"], legal, "tool mask")
    scores, detail = {}, {}
    if row["branch"] or row["policy"] == "rule":
        reply = fixed(obs, row["branch"] or row["policy"])
    elif len(legal) == 1:
        reply = rule(obs)
    else:
        scores, detail = model.score(obs, row["policy"])
        check(
            set(scores) == set(legal) and np.isfinite(list(scores.values())).all(),
            "score keys or values",
        )
        reply = max(scores, key=scores.get)
    for k, value in (("values", scores), ("detail", detail)):
        same(event[k], json.loads(json.dumps(value, allow_nan=False)), "policy " + k)
    tool = rule(obs) if event["fallback"] else reply
    check(
        event["reply"] == reply and event["chosen"] == tool and tool in legal,
        "reply or released tool",
    )
    return tool


def inspect(path, model=None):
    r = read(path / "result.json")
    with np.load(path / "trace.npz", allow_pickle=False) as z:
        x = dict(z)
    check(not r.get("shared") and 1 <= len(r["events"]) <= 8, "reused or missing trial")
    check(r["latch"] in ("none", "reset", "brief", "hard"), "unknown actuator fault")
    d = sensors(r, x)
    d.update(restock(r, x))
    images(x, r)
    m = Motion(x)
    probe = m.setup(r)
    same(r["probe_width"], probe, "probe width")
    first = identify(x["initial_rgb"])
    check(set(first) == {"R", "G"}, "initial SKU read")
    initial_error = max(
        float(np.linalg.norm(x["states"][r["initial"], 10 + i * 7 : 12 + i * 7] - first[tag]))
        for i, tag in enumerate("RG")
    )
    check(initial_error < 0.018, "initial fixed image inconsistent with physical item")
    xy = first[r["target"]]
    hint = movement(x["initial_rgb"], x["overview"], xy)
    memory = dict(
        xy=xy,
        fences=r["fences"],
        verified=not r["door"] and hint < 14,
        hint=hint,
        alarm=probe > 0.055,
        pushed=False,
        tested=False,
        scanned=0,
        attempts=0,
        missing=False,
    )
    action, status = "STOP", "continue"
    previous, forks, codes = None, [], []
    history = []
    for j, e in enumerate(r["events"], 1):
        check(
            status == "continue" and m.t == e["start"], "action after terminal event or unbilled time"
        )
        obs = dict(
            **memory,
            hand=x["proprio"][m.t].tolist(),
            tray=x["enc"][m.t].tolist(),
            remaining=r["budget"] - (m.t - r["decision"]),
            history=list(history),
        )
        clock(e, r, j, reserve(obs), previous)
        tool = query(r, obs, e, model)
        forks.append((tuple(history), m.t, prefix(x, m.t, memory["scanned"]), obs))
        previous = e
        m.issue("decide", x["proprio"][m.t, :3], e["ticks"])
        photo, found, width = None, {}, None
        try:
            if tool == "ASK":
                action, status = "REQUEST", "handoff"
            elif tool == "RESET":
                width = m.reset(r)
                memory.update(tested=True, alarm=width > 0.055)
            elif tool == "SCAN":
                m.issue("scan", PARK, 12)
                photo = memory["scanned"]
                image = x["scans"][photo]
                check(np.ptp(image) > 0, "empty scan image")
                found = identify(image)
                for tag, position in found.items():
                    i = ITEMS.index(tag)
                    code_xy = (
                        x["states"][m.t, 10 + 7 * i : 12 + 7 * i]
                        - 0.002 * x["states"][m.t, 48 + 6 * i : 50 + 6 * i]
                    )
                    codes.append(float(1000 * np.linalg.norm(code_xy - position)))
                pos = found.get(r["target"])
                memory.update(scanned=photo + 1, verified=pos is not None, missing=pos is None)
                if pos is not None:
                    memory["xy"] = pos
            elif tool == "PUSH":
                m.push(memory["xy"])
                memory.update(pushed=True, verified=False)
            else:
                check(
                    tool in ("GRASP", "TURN") and memory["verified"],
                    "grasp without a valid observation",
                )
                memory["attempts"] += 1
                if m.grab(memory["xy"], tool == "TURN"):
                    action, status = "SHIP", "complete"
                else:
                    memory["alarm"] = True
                width = m.lift_width
        except MotionTimeout:
            status = "servo_timeout"
        history.append(tool)
        for key, value in dict(photo=photo, found=found, width=width, end=m.t, status=status).items():
            same(e[key], value, "tool receipt." + key)
    check(
        status != "continue" and action == r["action"] and status == r["reason"], "terminal outcome"
    )
    d.update(m.verify())
    for key, value in truth(r, x).items():
        same(r[key], value, "label." + key)
    check(r["absent"] is (r["case"] == "stockout"), "stock mismatch")
    d.update(
        origin=digest(x["states"][0]),
        forks=forks,
        decoded_codes=len(codes),
        max_initial_code_error_mm=1000 * initial_error,
        code_errors_over_18mm=sum(v > 18 for v in codes),
        max_code_error_mm=max(codes, default=0.0),
        probe_alarm=probe > 0.055,
        pad_substeps=int(x["pads"][r["decision"] :].sum()),
        guard_substeps=int(x["guard"][r["decision"] :].sum()),
    )
    r["_audit"] = d
    return r


def assignments(plan, stage):
    results = {}
    for cfg in plan:
        i, j = cfg["i"], cfg["j"]
        if stage == "bank":
            worker = i % 4
            arms = [(b, "forced", b, 0) for b in ("stop", "care", "alternate")]
        else:
            worker = (i + 2 * j) % 4
            if stage == "stress":
                arms = [(f"multi-{d}", "multi", None, d) for d in (90, 260)] if j < 2 else []
            else:
                arms = [(p, p, None, 0) for p in ("rule", "one", "multi")]
        for suffix, policy, branch, delay in arms:
            path = Path(f"w{worker}/{i}-{j}-{suffix}")
            check(path not in results, "duplicate assignment")
            results[path] = dict(
                cfg, policy=policy, branch=branch, delay=delay, mode="static" if branch else "dynamic"
            )
    return results


def groups(bank, test):
    """Layouts and physical racks must each belong to just one train, validation or test block."""
    seen, seeds = {}, set()
    for plan, m, n in ((bank, 16, 5), (test, 6, 8)):
        check(
            len(plan) == m * n
            and {(r["i"], r["j"]) for r in plan} == {(i, j) for i in range(m) for j in range(n)},
            "missing design condition",
        )
        for r in plan:
            i = r["i"]
            split = "test" if m == 6 else ("train" if i < 12 else "val")
            check(r["split"] == split and r["seed"] not in seeds, "split or seed overlap")
            seeds.add(r["seed"])
            for name in ("rack", "layout"):
                identity = (name, json.dumps(r[name]))
                check(seen.setdefault(identity, (split, i)) == (split, i), "reused " + name)
    check(len(seen) == 44, "multiple fixtures or permutations per group")


def pair(rows, strict=False):
    """A common tool history defines a comparison only if waiting and physical receipts match."""
    origins, by_source, forks, timed, public = {}, {}, {}, {}, {}
    repeated, divergent, identical_start = 0, 0, 0
    for r in rows:
        source = r["i"], r["j"]
        d = r["_audit"]
        check(
            origins.setdefault(d["origin"], source) == source,
            "initial state reused between conditions",
        )
        visible = json.dumps(d["forks"][0][3], sort_keys=True)
        check(
            public.setdefault(visible, source) == source,
            "initial observation reused between conditions",
        )
        initial = (r["seed"], d["origin"], d["forks"][0])
        if source in by_source:
            check(by_source[source] == initial, "unmatched initial state or diagnostic prefix")
            identical_start += 1
        by_source[source] = initial
        for history, t, fingerprint, obs in d["forks"][1:]:
            key = source, history
            receipt = t, fingerprint, obs
            # Genuine latency differences may change physics. Identical wait histories must still agree.
            waits = tuple(e["ticks"] for e in r["events"][: len(history)])
            check(
                timed.setdefault((key, waits), receipt) == receipt,
                "same commands and waits yielded different physical histories",
            )
            if key in forks:
                if forks[key] == receipt:
                    repeated += 1
                else:
                    check(not strict, "forced runs diverged before a common intervention")
                    divergent += 1
            else:
                forks[key] = receipt
    return dict(
        conditions=len(by_source),
        unique_origins=len(origins),
        matched_initial=identical_start,
        matched_later_prefixes=repeated,
        divergent_later_prefixes=divergent,
    )


def source_record(path):
    row = read(path / "result.json")
    with np.load(path / "trace.npz", allow_pickle=False) as archive:
        x = dict(archive)
    return (digest(x["states"][0]), prefix(x, row["decision"], 0), row["events"][0]["obs"])


def split_evidence(rows, bank_root, eval_root=None):
    """Compare one canonical stop branch per fitted or calibration source. Stress intentionally pairs."""
    from design_f import bank

    evidence = {k: set() for k in ("origins", "prefixes", "observations")}
    for cfg in bank():
        i, j = cfg["i"], cfg["j"]
        path = bank_root / f"w{i % 4}/{i}-{j}-stop"
        origin, signature, obs = source_record(path)
        for key, value in zip(evidence, (origin, signature, json.dumps(obs, sort_keys=True))):
            check(value not in evidence[key], "reused bank " + key)
            evidence[key].add(value)
    references = {}
    for r in rows:
        i, j = r["i"], r["j"]
        d = r["_audit"]
        origin, signature, obs = d["origin"], d["forks"][0][2], d["forks"][0][3]
        check(
            origin not in evidence["origins"]
            and signature not in evidence["prefixes"]
            and json.dumps(obs, sort_keys=True) not in evidence["observations"],
            "overlap with bank",
        )
        if eval_root:
            if (i, j) not in references:
                path = eval_root / f"w{(i + 2 * j) % 4}/{i}-{j}-multi"
                references[i, j] = source_record(path)
            check(
                references[i, j] == (origin, signature, obs),
                "delay trial differs from undelayed input",
            )
    return dict(
        disjoint_bank_sources=len(evidence["origins"]), matched_zero_delay_sources=len(references)
    )


def workers(folder, paths, expected, bank, partial):
    scenes, software = {}, set()
    model = None if bank else hashlib.sha256((ROOT / "fit1/model.npz").read_bytes()).hexdigest()
    for p in paths:
        cfg = expected[p]
        i, kind = cfg["i"], cfg["kind"]
        environment = read(folder / p.parent / f"{i}-{kind}-env.json")
        for field in ("rack", "fences"):
            same(environment[field], cfg[field], "environment " + field)
        check(environment["model"] == model, "wrong fitted artifact")
        check(
            environment["lift"] == "2067777cb8b532e9263dd09fd6448c41cc31224bb27be4a3b734010ae13eb540",
            "wrong source asset",
        )
        software.add(tuple(environment[k] for k in ("mujoco", "numpy", "python")))
        check(
            scenes.setdefault((i, kind), environment["scene"]) == environment["scene"],
            "changed scene",
        )
    check(len(software) == 1 and len(scenes) == len(set(scenes.values())), "worker identity")
    if not partial:
        for i in range(4):
            done = read(folder / f"w{i}/done.json")
            check(
                done["seconds"] > 0 and done["rows"] == sum(p.parts[0] == f"w{i}" for p in expected),
                "missing worker runs",
            )
    return len(scenes)


def coverage(rows):
    events = [e for r in rows for e in r["events"]]
    detail = [r["_audit"] for r in rows]
    steps = sum(r["ticks"] for r in rows)
    out = dict(
        runs=len(rows),
        conditions=len({(r["i"], r["j"]) for r in rows}),
        layouts=len({r["layout"] for r in rows}),
        physical_steps=steps,
        substeps=25 * steps,
        decisions=len(events),
        scored=sum(bool(e["values"]) for e in events),
        fallback=sum(e["fallback"] for e in events),
        waits=sum(e["ticks"] for e in events),
        choices=dict(Counter(e["chosen"] for e in events)),
        action=dict(Counter(r["action"] for r in rows)),
        end_reasons=dict(Counter(r["reason"] for r in rows)),
        reset_alarm=sum(e["chosen"] == "RESET" and e["width"] > 0.055 for e in events),
        latch_counts=dict(Counter(r["latch"] for r in rows)),
    )
    for k in (
        "wrong",
        "wrong_pick",
        "drop",
        "contact",
        "guard",
        "late",
        "delivered",
        "absent",
        "success",
    ):
        out[k] = sum(r[k] for r in rows)
    for k in (
        "probe_alarm",
        "inhibited_steps",
        "decoded_codes",
        "code_errors_over_18mm",
        "pad_substeps",
        "guard_substeps",
        "predecision_guard",
        "predecision_contact",
    ):
        out[k] = sum(d[k] for d in detail)
    for k in detail[0]:
        if k.startswith("max_"):
            out[k] = max(d[k] for d in detail)
    return out


def audit(folder, stage, partial=False):
    from design_f import bank, evaluation

    check(stage in ("bank", "eval", "stress"), "stage")
    training = stage == "bank"
    bank_plan = read(ROOT / "bank_plan.json")
    same(bank_plan, bank(), "bank design")
    test_plan = evaluation() if training else read(ROOT / "test_plan.json")
    if not training:
        same(test_plan, evaluation(), "test design")
    groups(bank_plan, test_plan)
    expected = assignments(bank_plan if training else test_plan, stage)
    check(
        len(expected) == {"bank": 240, "eval": 144, "stress": 24}[stage],
        "incomplete planned assignments",
    )
    paths = {p.parent.relative_to(folder) for p in folder.glob("w*/*/result.json")}
    traces = {p.parent.relative_to(folder) for p in folder.glob("w*/*/trace.npz")}
    check(paths and paths <= traces <= expected.keys(), "unplanned runs or missing traces")
    if not partial:
        check(paths == traces == set(expected), "missing assignments")
    scenes = workers(folder, paths, expected, training, partial)
    model = None
    if not training:
        from plan_f import Planner

        model = Planner(ROOT / "fit1/model.npz")
    rows = []
    for rel in sorted(paths):
        try:
            r = inspect(folder / rel, model)
            for key, value in expected[rel].items():
                same(r[key], value, "assignment." + key)
            rows.append(r)
        except Exception as exc:
            raise ValueError(f"{rel}: {exc}") from exc
    result = dict(
        stage=stage,
        partial=partial,
        scenes=scenes,
        pairing=pair(rows, strict=training),
        coverage=coverage(rows),
    )
    if training:
        result["splits"] = {
            name: coverage([r for r in rows if r["split"] == name])
            for name in sorted({r["split"] for r in rows})
        }
    elif not partial:
        result["separation"] = split_evidence(
            rows, ROOT / "bank1", ROOT / "eval1" if stage == "stress" else None
        )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--bank", action="store_true")
    group.add_argument("--stress", action="store_true")
    cli.add_argument(
        "--partial", action="store_true", help="skip unfinished trials and cross-batch checks"
    )
    args = cli.parse_args()
    cohort = "bank" if args.bank else ("stress" if args.stress else "eval")
    print(json.dumps(audit(ROOT / args.folder, cohort, args.partial), indent=2, allow_nan=False))
