"""Build the assembly cell in memory. No modifications to demonstration files."""

import sys
import xml.etree.ElementTree as ET

import numpy as np

from assets import HERE, path


def values(seq):
    return " ".join(f"{v:.9g}" for v in seq)


def make_cell(xml):
    root = ET.fromstring(xml)
    world = root.find("worldbody")
    assert world.find("body[@name='peg1']").get("pos") == "0.23 0.1 0.85"
    assert len(list(world.iter("joint"))) == 11
    body = ET.SubElement(world, "body", name="cell_fixture", pos="0 0 0.82")

    def geom(name, pos, size, color, physical=False, shape="box", angle=0):
        fields = dict(
            name="cell_" + name,
            type=shape,
            pos=values(pos),
            size=values(size),
            rgba=values((*color, 1)),
            group="1",
            contype=str(int(physical)),
            conaffinity=str(int(physical)),
            quat=values((np.cos(angle / 2), 0, 0, np.sin(angle / 2))),
        )
        ET.SubElement(body, "geom", **fields)

    steel = (0.21, 0.29, 0.37)
    light = (0.63, 0.69, 0.74)
    yellow = (1, 0.63, 0.06)
    teal = (0.015, 0.57, 0.57)
    dark = (0.055, 0.095, 0.15)
    # Incoming parts nest, open on the transfer side.
    for i, (x, y, w, h) in enumerate(
        [
            (-0.245, 0.135, 0.008, 0.122),
            (-0.132, 0.251, 0.105, 0.006),
            (-0.132, 0.019, 0.105, 0.006),
        ]
    ):
        geom(f"rail{i}", (x, y, 0.009), (w, h, 0.009), steel, True)
        geom(f"cap{i}", (x, y, 0.0183), (w * 0.85, h * 0.85, 0.0003), light)
    for i, (x, y) in enumerate([(-0.244, 0.04), (-0.244, 0.23)]):
        geom(f"pin{i}", (x, y, 0.018), (0.005, 0.007), dark, True, "cylinder")
    # Three low retaining edges on the locating fixture, open toward the robot.
    for i, (x, y, w, h) in enumerate(
        [
            (0.343, 0.10, 0.009, 0.096),
            (0.244, 0.192, 0.09, 0.006),
            (0.244, 0.008, 0.09, 0.006),
        ]
    ):
        geom(f"jaw{i}", (x, y, 0.007), (w, h, 0.007), steel, True)
        geom(f"inlay{i}", (x, y, 0.0142), (w * 0.80, h * 0.80, 0.0002), teal)
    geom("guard", (0.035, -0.066, 0.027), (0.009, 0.111, 0.027), dark, True)
    for i in range(8):
        geom(
            f"warning{i}",
            (0.035, -0.157 + 0.026 * i, 0.0543),
            (0.008, 0.006, 0.0003),
            yellow,
            angle=0.29,
        )
    for i in range(7):
        geom(
            f"mark{i}",
            (0.039, 0.076 + i * 0.025, 0.00015),
            (0.002, 0.007, 0.00015),
            yellow,
        )
    for i, (x, y, color) in enumerate([(-0.129, 0.132, yellow), (0.23, 0.1, teal)]):
        for j, sign in enumerate([-1, 1]):
            geom(
                f"zone{i}_{j}",
                (x, y + sign * 0.078, 0.00012),
                (0.078, 0.0016, 0.00012),
                color,
            )
            geom(
                f"edge{i}_{j}",
                (x + sign * 0.078, y, 0.00012),
                (0.0016, 0.078, 0.00012),
                color,
            )
    for i in range(3):
        for j, sgn in enumerate([-1, 1]):
            geom(
                f"flow{i}_{j}",
                (-0.015 + i * 0.027, 0.122 + sgn * 0.009, 0.0003),
                (0.012, 0.002, 0.00018),
                teal,
                angle=-sgn * 0.74,
            )
    # Fixed inspection view with its optical axis pointing down onto the cell.
    ET.SubElement(
        world,
        "camera",
        name="inspection",
        pos="0.015 0.085 1.78",
        xyaxes="1 0 0 0 1 0",
        fovy="44",
    )
    ET.SubElement(
        world,
        "camera",
        name="overview",
        pos="0.55 -0.56 1.46",
        xyaxes="0.765 0.644 0 -0.381 0.453 0.806",
        fovy="43",
    )
    return ET.tostring(root, encoding="unicode")


KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
RGB = "agentview_image"


def new_env(task):
    sys.path.insert(0, str(HERE.parent / "franka-visual/scripts"))
    import render_compat

    render_compat.install()
    import robomimic.utils.env_utils as E
    import robomimic.utils.file_utils as F
    import robomimic.utils.obs_utils as O

    meta = F.get_env_metadata_from_dataset(str(path(task)))
    meta["env_kwargs"].update(
        camera_names=["agentview"], camera_heights=84, camera_widths=84
    )
    O.initialize_obs_utils_with_obs_specs(
        {"obs": {"low_dim": list(KEYS), "rgb": [RGB]}}
    )
    return E.create_env_from_metadata(
        meta, render=False, render_offscreen=True, use_image_obs=True
    )


def initial(d):
    return dict(
        model=d.attrs["model_file"],
        ep_meta=d.attrs.get("ep_meta", "{}"),
        states=d["states"][0],
    )


def touch(sim):
    hits = []
    for c in sim.data.contact[: sim.data.ncon]:
        names = [sim.model.geom_id2name(g) or str(g) for g in (c.geom1, c.geom2)]
        if any(n.startswith("cell_") for n in names):
            hits.append(names)
    return hits


def nest(d, offset):
    state = initial(d)
    state["model"] = make_cell(state["model"])
    state["states"] = state["states"].copy()
    state["states"][11] += offset / 1000
    return state


def build(data, offset):
    s = nest(data, offset)
    tree = ET.fromstring(s["model"])
    for name in ["cell_rail2", "cell_cap2"]:
        piece = tree.find(f"worldbody/body[@name='cell_fixture']/geom[@name='{name}']")
        if name == "cell_rail2":
            assert piece.get("contype") == "1" and piece.get("conaffinity") == "1"
        x, y, z = map(float, piece.get("pos").split())
        assert y == 0.019
        piece.set("pos", values((x, y - 0.020, z)))
    s["model"] = ET.tostring(tree, encoding="unicode")
    return s


def policy_input(obs):
    rgb = obs[RGB]
    prop = np.concatenate([obs[k] for k in KEYS]).astype(np.float32)
    if (
        rgb.dtype != np.uint8
        or rgb.shape != (84, 84, 3)
        or prop.shape != (9,)
        or not np.isfinite(prop).all()
    ):
        raise ValueError("bad observation")
    return rgb.copy(), prop


def diagnostic(base, task):
    # Simulator geometry is reserved for offline diagnostics, never passed to Controller.
    if task != "square":
        raise ValueError(task)
    obj = base.nuts[base.nut_id]
    goal = base.sim.data.body_xpos[base.peg1_body_id, :2]
    xyz = base.sim.data.body_xpos[base.sim.model.body_name2id(obj.root_body)]
    contact = base._check_grasp(
        gripper=base.robots[0].gripper, object_geoms=obj.contact_geoms
    )
    return np.r_[xyz, float(contact), goal]


def measure(diag, prop, success):
    xy = float(np.linalg.norm(diag[:2] - diag[4:]) * 1000)
    z = float((diag[2] - 0.83) * 1000)
    gap = float(abs(prop[7] - prop[8]) * 1000)
    reach = float(np.linalg.norm(prop[:3] - diag[:3]) * 1000)
    ok = bool(
        success
        and xy <= 6
        and abs(z) <= 3
        and not diag[3]
        and reach >= 60
        and gap >= 50
    )
    return xy, z, gap, reach, ok
