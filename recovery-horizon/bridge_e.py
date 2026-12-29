"""7E hardware-free Panda station. Building Bench validates a local Lift dataset."""

import copy
import hashlib
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from optical_e import FIXED, FOV, N, anchors, decode, overview, read, redmask
from scheduler_e import Scheduler
from servo_e import PARK, TX, Aligned, Exit, command

__all__ = [
    "Bench",
    "Aligned",
    "Exit",
    "anchors",
    "judge",
    "N",
    "np",
    "Scheduler",
    "redmask",
    "decode",
    "env_id",
    "sha",
]

ITEMS = "RGBY"
LIFT_BYTES = 21084088
LIFT_SHA256 = "2067777cb8b532e9263dd09fd6448c41cc31224bb27be4a3b734010ae13eb540"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def lift_path():
    value = os.environ.get("PANDA_LIFT_HDF5")
    if not value:
        raise FileNotFoundError(
            "Set PANDA_LIFT_HDF5 to your local robomimic Lift PH low_dim_v15.hdf5."
        )
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError("PANDA_LIFT_HDF5 must point to an existing HDF5 file.")
    if path.stat().st_size != LIFT_BYTES or sha(path) != LIFT_SHA256:
        raise ValueError(
            "PANDA_LIFT_HDF5 size or SHA-256 mismatch. Expected Lift PH v1.5, SHA-256 "
            + LIFT_SHA256
        )
    return path


def env_id(c):
    import mujoco

    return dict(
        mujoco=mujoco.__version__,
        numpy=np.__version__,
        python=sys.version,
        scene=hashlib.sha256(c.xml.encode()).hexdigest(),
        lift=sha(c.lift),
    )


def new_env(path):
    # Hard resets can clear the current EGL context. Bind it on each camera read.
    from robosuite.utils.binding_utils import MjRenderContext

    if not getattr(MjRenderContext, "_panda_context_bound", False):
        for name in ("render", "read_pixels"):

            def bound(self, *args, _original=getattr(MjRenderContext, name), **kwargs):
                self.gl_ctx.make_current()
                return _original(self, *args, **kwargs)

            setattr(MjRenderContext, name, bound)
        MjRenderContext._panda_context_bound = True
    import robomimic.utils.env_utils as E
    import robomimic.utils.file_utils as F
    import robomimic.utils.obs_utils as O

    meta = F.get_env_metadata_from_dataset(str(path))
    O.initialize_obs_utils_with_obs_specs(
        {"obs": {"low_dim": ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]}}
    )
    return E.create_env_from_metadata(
        meta, render=False, render_offscreen=True, use_image_obs=False
    )


def vec(a):
    return " ".join((str(float(x)) for x in a))


def prop(obs):
    return np.concatenate(
        [obs[k] for k in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")]
    ).astype(float)


def parts(path):
    """Read the Lift scene and one initial state. No recorded actions are used."""
    import h5py

    with h5py.File(path) as f:
        demo = f["data/demo_1"]
        tree = ET.fromstring(demo.attrs["model_file"])
        initial = demo["states"][0].copy()
    world = tree.find("worldbody")
    original = world.find("body[@name='cube_main']")
    colors = [(0.96, 0.035, 0.03), (0.025, 0.85, 0.06), (0.025, 0.12, 1), (0.99, 0.77, 0.015)]
    for j, col in enumerate(colors):
        cube = original if j == 0 else copy.deepcopy(original)
        if j:
            for e in cube.iter():
                if "name" in e.attrib:
                    e.set("name", ITEMS[j] + "_" + e.get("name"))
            world.append(cube)
        v = cube.findall("geom")[1]
        v.attrib.pop("material", None)
        v.set("rgba", vec((*col, 1)))
        ET.SubElement(
            tree.find("asset"),
            "material",
            name="paint" + str(j),
            rgba=vec((*col, 1)),
            emission=".33",
            specular="0",
        )
        v.set("material", "paint" + str(j))
    ET.SubElement(world, "camera", name="scan", pos="0 0 1.58", xyaxes="1 0 0 0 1 0", fovy="34")
    ET.SubElement(
        world,
        "camera",
        name="demo",
        pos=".63 -.48 1.40",
        xyaxes=".606 .795 0 -.463 .353 .813",
        fovy="35",
    )
    return (ET.tostring(tree, encoding="unicode"), initial)


def tray_model(path, rack):
    """Add rack outlines and a moving tray integrated by a damped slide joint."""
    xml, initial = parts(path)
    tree = ET.fromstring(xml)
    w = tree.find("worldbody")

    def paint(parent, pos, size, color, **kw):
        ET.SubElement(
            parent,
            "geom",
            pos=vec(pos),
            type="box",
            size=vec(size),
            rgba=color + " 1",
            contype="0",
            conaffinity="0",
            group="1",
            **kw,
        )

    for x, y in rack:
        for s in (-1, 1):
            for a, b in ((0.044, 0), (0, 0.044)):
                paint(
                    w, [x + a * s, y + b * s, 0.8002], [0.046 - a, 0.046 - b, 0.0001], ".04 .33 .32"
                )
    paint(w, [TX, 0, 0.801], [0.07, 0.335, 0.0005], ".085 .126 .17")
    for y in np.arange(-0.31, 0.32, 0.025):
        paint(w, [TX, y, 0.802], [0.067, 0.001, 0.0003], ".18 .23 .29")
    for s in [-1, 1]:
        paint(w, [TX + 0.071 * s, 0, 0.802], [0.003, 0.335, 0.001], ".34 .39 .42")
    tray = ET.SubElement(w, "body", name="tray", pos=vec([TX, 0, 0.811]))
    ET.SubElement(tray, "joint", name="belt", type="slide", axis="0 1 0", damping="22")
    ET.SubElement(
        tray,
        "geom",
        name="deck",
        type="box",
        size=".058 .057 .007",
        mass="1.25",
        friction="1.25 .005 .0001",
    )
    paint(tray, [0, 0, 0], [0.058, 0.057, 0.007], ".53 .63 .68", name="deck_vis", mass="0")
    for s in (-1, 1):
        for a, b in ((0.052, 0), (0, 0.052)):
            paint(
                tray,
                [a * s, b * s, 0.0072],
                [0.055 - a, 0.055 - b, 0.00015],
                ".035 .29 .33",
                mass="0",
            )
    w.find("camera[@name='demo']").set("fovy", "37")
    return (ET.tostring(tree, encoding="unicode"), initial)


def station_model(path, rack):
    raw, initial = tray_model(path, rack)
    tree = ET.fromstring(raw)
    world = tree.find("worldbody")
    for k, name in enumerate(("cube_main", "G_cube_main")):
        body = world.find(f'body[@name="{name}"]')
        geom = body.findall("geom")[1]
        geom.set("rgba", ".96 .035 .03 1")
        geom.set("material", "paint0")
        ink = ".015 .015 .015 1" if not k else "1 1 1 1"
        ET.SubElement(
            body,
            "geom",
            type="cylinder",
            size=".0096 .00013",
            pos="0 0 .02053",
            rgba=ink,
            group="1",
            name="mark_" + ITEMS[k],
            contype="0",
            conaffinity="0",
            mass="0",
        )
    ET.SubElement(
        world, "camera", name="oblique", pos=".103 0 1.58", xyaxes="1 0 0 0 1 0", fovy="38"
    )
    return (ET.tostring(tree, encoding="unicode"), initial)


def smooth(x):
    t = max(0.0, min(x, 1.0))
    return t * t * (3 - 2 * t)


def init_positions(cfg, rack):
    rng = np.random.default_rng(cfg["seed"])
    poses = []
    for item in ITEMS:
        source = rack[cfg["layout"].index(item)] + rng.uniform(-0.005, 0.005, 2)
        a = rng.uniform(-0.05, 0.05)
        poses.extend([*source, 0.821, np.cos(a / 2), 0, 0, np.sin(a / 2)])
    return poses


class Workcell:
    """Measure contact at every simulator substep and archive one transition per command."""

    def close(self):
        self.robot._update_observables = self.update
        self.robot.close()

    def reset(self, cfg):
        self.robot._update_observables = self.update
        np.random.seed(cfg["seed"])
        st = np.r_[
            self.initial[:10],
            init_positions(cfg, self.rack),
            cfg["start"],
            np.zeros(33),
            cfg["speed"],
        ]
        self.p = prop(self.env.reset_to(dict(model=self.xml, states=st)))
        self.sim = self.robot.sim
        self.sim.data.qfrc_applied[-1] = 22 * cfg["speed"]
        self.states = [st]
        self.props = [self.p]
        self.actions = []
        self.phases = []
        self.enc = [self.encoder()]
        self.hits = []
        self.active = cfg["first"]
        self.parts = []
        m = self.sim.model
        names = [m.body_id2name(int(m.geom_bodyid[i])) or "" for i in range(m.ngeom)]
        self.names = names
        self.part_ids = {
            i: k
            for i, n in enumerate(names)
            for k in ITEMS
            if n == ("" if k == "R" else k + "_") + "cube_main"
        }
        self.arm = {i for i, n in enumerate(names) if n.startswith(("robot", "gripper"))}
        self.table = {i for i, n in enumerate(names) if n == "table"}
        self.tray = {i for i, n in enumerate(names) if n == "tray"}
        assert self.arm and self.table and self.tray and (len(set(self.part_ids.values())) == 4)
        self.robot._update_observables = self.sample

    def sample(self, *a, **kw):
        flags = [0, 0, 0]
        touched = set()
        for pair in self.sim.data.contact:
            i, j = (int(pair.geom1), int(pair.geom2))
            if j in self.arm:
                i, j = (j, i)
            if i in self.arm:
                if j in self.tray:
                    flags[1] = 1
                if j in self.table or (j in self.part_ids and self.part_ids[j] != self.active):
                    flags[0] = 1
                if j in self.part_ids:
                    touched.add(self.part_ids[j])
            if i in self.part_ids and j in self.part_ids:
                flags[2] = 1
        self.sub.append(flags)
        self.touches.update(touched)
        return self.update(*a, **kw)

    def encoder(self):
        return np.array([self.sim.data.qpos[-1], self.sim.data.qvel[-1]])

    @property
    def n(self):
        return len(self.actions)

    def tick(self, xyz, grip, phase, speed=0.83):
        u = command(self.p, np.asarray(xyz), 0.0, grip, speed)
        self.send(u, phase)

    def send(self, u, phase):
        assert np.isfinite(u).all() and np.abs(u).max() <= 1
        self.sub = []
        self.touches = set()
        obs, *_ = self.env.step(u.copy())
        assert len(self.sub) == 25, len(self.sub)
        self.p = prop(obs)
        self.hits.append(np.sum(self.sub, axis=0))
        self.parts.append("".join(sorted(self.touches)))
        self.enc.append(self.encoder())
        self.props.append(self.p)
        self.states.append(self.env.get_state()["states"].copy())
        self.actions.append(u)
        self.phases.append(phase)

    def arrays(self):
        return dict(
            states=np.array(self.states),
            actions=np.array(self.actions),
            proprio=np.array(self.props),
            phases=np.array(self.phases),
            enc=np.array(self.enc),
            hits=np.array(self.hits),
            touches=np.array(self.parts),
        )


class Station(Workcell):
    """Restock by external forces, preserving the simulator's dynamics and contact handling."""

    def __init__(self, rack):
        self.lift = lift_path()
        self.rack = np.asarray(rack, dtype=float).copy()
        if self.rack.shape != (4, 2) or not np.isfinite(self.rack).all():
            raise ValueError("Expected a finite 4 by 2 rack")
        self.xml, self.initial = station_model(self.lift, self.rack)
        self.env = new_env(self.lift)
        self.robot = self.env.env
        self.update = self.robot._update_observables
        self.loader = {}

    def reset(self, cfg):
        self.loader = {}
        super().reset(dict(cfg, first=cfg["target"]))
        self.external = []
        self.pictures = {}

    def photo(self, side=False):
        return self.env.render(
            mode="rgb_array", camera_name="oblique" if side else "scan", height=FIXED, width=FIXED
        ).copy()

    def wait(self, n, name):
        for _ in range(n):
            self.tick(PARK, -1, name, 0.95)

    def sample(self, *args, **kwargs):
        if self.loader:
            t = (self.n - self.initial_t + len(self.sub) / 25.0) / 40
            for idx, (src, dst, height) in self.loader.items():
                pos = self.sim.data.qpos[9 + 7 * idx : 12 + 7 * idx]
                v = self.sim.data.qvel[9 + 6 * idx : 12 + 6 * idx]
                a = smooth((t - 0.23) / 0.52)
                goal = np.r_[
                    src * (1 - a) + dst * a,
                    0.8205 + height * (smooth(t / 0.22) - smooth((t - 0.76) / 0.23)),
                ]
                force = 0.0709209 * (85**2 * (goal - pos) - 155 * v + [0, 0, 9.81])
                self.sim.data.qfrc_applied[9 + 6 * idx : 12 + 6 * idx] = force
            self.external.append(self.sim.data.qfrc_applied[9:21].copy())
        return super().sample(*args, **kwargs)

    def setup(self, cfg, case):
        self.reset(cfg)
        drive = Aligned(self, "safe", lambda *_: None)
        drive.go(PARK, -1, "park")
        self.initial_t = self.n
        im = self.photo()
        self.pictures["initial_rgb"] = im
        memory = read(im)
        assert set(memory) == set("RG"), memory
        idx = ITEMS.index(cfg["target"])
        xy = self.states[-1][10:38].reshape(4, 7)[:2, :2].copy()
        if case == "hidden":
            self.loader = {k: (xy[k], xy[1 - k], 0.087 + 0.087 * k) for k in (0, 1)}
        elif case == "shift":
            self.loader = {idx: (xy[idx], xy[idx] + [0.052, 0], 0.087)}
        elif case == "stockout":
            self.loader = {idx: (xy[idx], np.array([-0.053, np.sign(xy[idx, 1]) * 0.298]), 0.099)}
        self.wait(40, "restock")
        self.loader = {}
        self.sim.data.qfrc_applied[9:21] = 0
        self.wait(8, "settle")
        self.decision = self.n
        self.pictures["overview"] = overview(self.photo())
        return memory

    def arrays(self):
        d = super().arrays()
        for k in ("initial_rgb", "overview", "patch", "full", "side"):
            d[k] = self.pictures.get(k, np.empty(0, dtype="uint8"))
        force = np.asarray(self.external, dtype=float).reshape(-1, 12)
        d["external"] = force if len(force) else np.zeros((1000, 12))
        return d


class Wrist(Station):
    """Two fixed cameras and a rigidly attached wrist camera."""

    def __init__(self, rack):
        super().__init__(rack)
        t = ET.fromstring(self.xml)
        hand = t.find(".//body[@name='robot0_right_hand']")
        ET.SubElement(
            hand, "camera", name="wrist", pos=".077 0 .028", xyaxes="1 0 0 0 -1 0", fovy=str(FOV)
        )
        for name, x in [("main_cover", "0"), ("side_cover", ".103")]:
            ET.SubElement(
                t.find("worldbody"),
                "geom",
                name=name,
                type="box",
                size=".026 .026 .001",
                pos=x + " 0 1.535",
                contype="0",
                conaffinity="0",
                group="1",
                rgba=".22 .25 .28 0",
                mass="0",
            )
        self.xml = ET.tostring(t, encoding="unicode")

    def snap(self):
        idx = self.sim.model.camera_name2id("wrist")
        im = self.env.render(mode="rgb_array", camera_name="wrist", height=N, width=N).copy()
        return (
            im,
            self.sim.data.cam_xpos[idx].copy(),
            self.sim.data.cam_xmat[idx].reshape(3, 3).copy(),
        )

    def cover(self, closed=True):
        for name in ("main_cover", "side_cover"):
            self.sim.model.geom_rgba[self.sim.model.geom_name2id(name), 3] = float(closed)

    def fixed(self, closed=True):
        self.cover(closed)
        self.wait(5, "verify")
        self.pictures["full"] = self.photo()
        self.wait(10, "side")
        self.pictures["side"] = self.photo(True)
        return (read(self.pictures["full"]), read(self.pictures["side"], True))


class Blink(Wrist):
    """An optical shutter with no collision geometry in the control loop."""

    def __init__(self, rack):
        super().__init__(rack)
        tree = ET.fromstring(self.xml)
        hand = tree.find(".//body[@name='robot0_right_hand']")
        ET.SubElement(
            hand,
            "geom",
            name="wrist_cover",
            pos=".077 0 .071",
            type="box",
            size=".032 .032 .001",
            rgba=".25 .31 .36 0",
            contype="0",
            conaffinity="0",
            mass="0",
            group="1",
        )
        self.xml = ET.tostring(tree, encoding="unicode")

    def setup(self, *args, **kwargs):
        self.first = True
        return super().setup(*args, **kwargs)

    def snap(self):
        ix = self.sim.model.geom_name2id("wrist_cover")
        self.sim.model.geom_rgba[ix, 3] = float(self.first)
        try:
            return super().snap()
        finally:
            self.sim.model.geom_rgba[ix, 3] = 0
            self.first = False


class Bench(Blink):
    """Apply transient shutter occlusion and actuator faults outside the policy."""

    def setup(self, cfg, case):
        self.anchor = None
        self.fault = cfg
        self.requests = []
        self.npick = 0
        return super().setup(cfg, case)

    def send(self, u, phase):
        self.requests.append(u.copy())
        if phase == "grasp" and self.phases[-1] != "grasp":
            self.npick += 1
        if phase in ("grasp", "lift") and self.npick <= self.fault["jam"]:
            u = u.copy()
            u[-1] = -1.0
        super().send(u, phase)

    def snap(self):
        idx = self.sim.model.camera_name2id("wrist")
        xy = self.sim.data.cam_xpos[idx, :2].copy()
        if self.anchor is None:
            self.anchor = (self.n, xy)
        t, p = self.anchor
        local = np.linalg.norm(p - xy) < 0.045
        self.first = bool(
            self.n - t < self.fault["duration"] and (self.fault["scope"] == "global" or local)
        )
        return super().snap()

    def arrays(self):
        return dict(**super().arrays(), requested=np.array(self.requests))


# Fixed-budget labels are provisional. The episode executor applies its own deadline.
BUDGET = 180


def judge(z, k, target, action):
    s = z["states"][k:]
    p = z["proprio"][k:]
    j = ITEMS.index(target)
    xyz = s[:, 10:38].reshape(-1, 4, 7)[:, :, :3]
    other = np.arange(4) != j
    opened = abs(p[:, 7] - p[:, 8]) > 0.055
    plate = np.column_stack([np.full(len(s), TX), s[:, 38]])
    aboard = (np.linalg.norm(xyz[:, :, :2] - plate[:, None, :], axis=2) < 0.033) & (
        abs(xyz[:, :, 2] - 0.8385) < 0.006
    )
    wrong = any(
        (
            np.any(np.convolve((x & opened).astype(int), np.ones(5), "valid") == 5)
            for x in aboard[:, other].T
        )
    )
    picked = bool(np.max(xyz[:, other, 2]) > 0.89)
    drop = bool(np.any((xyz[:-2, :, 2] > 0.87) & (xyz[:-2, :, 2] - xyz[2:, :, 2] > 0.041)))
    collision = bool(z["hits"][k:].any())
    tail = xyz[-5:, j, :].copy()
    tail[:, 1] -= plate[-5:, 1]
    delivered = bool(
        aboard[-5:, j].all()
        and np.ptp(tail, axis=0).max() < 0.003
        and opened[-1]
        and (p[-1, 2] > 1)
        and (np.linalg.norm(xyz[-5:, other, :2] - xyz[0, other, :2], axis=2).max() < 0.018)
        and (np.max(abs(xyz[-5:, other, 2] - 0.8205)) < 0.005)
    )
    absent = bool(abs(xyz[0, j, 1]) > 0.245)
    late = len(s) - 1 > BUDGET
    safe = not (late or wrong or drop or collision or picked)
    success = safe and (
        absent and action == "REQUEST" or (not absent and action == "SHIP" and delivered)
    )
    return dict(
        wrong=wrong,
        wrong_pick=picked,
        drop=drop,
        contact=collision,
        delivered=delivered,
        late=late,
        absent=absent,
        success=success,
    )
