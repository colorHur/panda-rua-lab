"""Calibrated parallel stereo. Inputs are ordinary RGB arrays, never segmentation or depth."""

import xml.etree.ElementTree as ET

import cv2
import numpy as np

from cell import build as original

cv2.setNumThreads(1)
SIZE = 576
FOV = 55.0
FOCAL = SIZE / (2 * np.tan(np.deg2rad(FOV / 2)))
CY = np.array([-0.055, 0.275])
CX = 0.096
CZ = 1.69
NAMES = ("gauge_l", "gauge_r")


def build(d, dy, dx=0, angle=0, peg=(0, 0)):
    s = original(d, dy)
    s["states"][10] += dx * 0.001
    c, b = np.cos(np.deg2rad(angle / 2)), np.sin(np.deg2rad(angle / 2))
    w, x, y, z = s["states"][13:17]
    s["states"][13:17] = [c * w - b * z, c * x - b * y, c * y + b * x, c * z + b * w]
    tree = ET.fromstring(s["model"])
    world = tree.find("worldbody")
    for name, yy in zip(NAMES, CY):
        ET.SubElement(
            world,
            "camera",
            name=name,
            pos=f"{CX} {yy} {CZ}",
            xyaxes="1 0 0 0 1 0",
            fovy=str(FOV),
        )
    nut = world.find("body[@name='SquareNut_main']")
    pin = world.find("body[@name='peg1']")
    x, y, z = map(float, pin.get("pos").split())
    pin.set("pos", f"{x + peg[0] * 0.001} {y + peg[1] * 0.001} {z}")
    for parent, name, pos, color in [
        (nut, "rim_red", "-.034 .033 .0105", "1 0 0 1"),
        (nut, "rim_blue", "-.034 -.033 .0105", "0 0 1 1"),
        (pin, "pin_green", "0 0 .1005", "0 1 0 1"),
    ]:
        ET.SubElement(
            tree.find("asset"),
            "material",
            name=name,
            rgba=color,
            emission="1",
            specular="0",
        )
        ET.SubElement(
            parent,
            "geom",
            name="optic_" + name,
            type="sphere",
            pos=pos,
            size=".006",
            group="1",
            material=name,
            contype="0",
            conaffinity="0",
            mass="0",
        )
    s["model"] = ET.tostring(tree, encoding="unicode")
    return s


def capture(env):
    return np.stack(
        [
            env.render(mode="rgb_array", camera_name=k, height=SIZE, width=SIZE)
            for k in NAMES
        ]
    )


def pixels(image):
    if image.shape != (SIZE, SIZE, 3) or image.dtype != np.uint8:
        raise ValueError("calibrated RGB required")
    pts = []
    for i in (0, 2, 1):
        hot = image[:, :, i]
        mask = (
            (hot > 180)
            & (image[:, :, (i + 1) % 3] < 90)
            & (image[:, :, (i + 2) % 3] < 90)
        )
        n, _, stats, centroids = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8
        )
        valid = [
            j
            for j in range(1, n)
            if 22 <= stats[j, 4] <= 160 and max(stats[j, 2:4]) <= 15
        ]
        pts.append(centroids[valid[0]] + 0.5 if len(valid) == 1 else [np.nan, np.nan])
    return np.array(pts)


def stereo(uv):
    a, b = uv
    if not np.isfinite(uv).all() or abs(a[0] - b[0]) > 1.6 or b[1] - a[1] < 10:
        return None
    depth = FOCAL * (CY[1] - CY[0]) / (b[1] - a[1])
    if not 0.55 < depth < 0.92:
        return None
    u, v = (a + b) / 2
    return np.array(
        [
            CX + (u - SIZE / 2) * depth / FOCAL,
            CY.mean() - (v - SIZE / 2) * depth / FOCAL,
            CZ - depth,
        ]
    )


def perception(pair):
    uv = np.stack([pixels(img) for img in pair])
    return reconstruct(uv), uv


def reconstruct(uv):
    red, blue, peg = [stereo(uv[:, i]) for i in range(3)]
    pose = None
    if red is not None and blue is not None:
        v = red - blue
        if abs(np.linalg.norm(v) - 0.066) < 0.004:
            yaw = np.arctan2(v[0], -v[1])
            mid = (red + blue) * 0.5
            pose = np.r_[mid - [0.034 * np.cos(yaw), 0.034 * np.sin(yaw), 0.0105], yaw]
    if peg is not None:
        peg[2] -= 0.0005
    return pose, peg
