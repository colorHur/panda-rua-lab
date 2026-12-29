"""7E calibrated RGB readers. No privileged scene or identity inputs."""

import cv2
import numpy as np

cv2.setNumThreads(1)
FIXED = 448
N = 384
FOV = 57
F = N / (2 * np.tan(np.deg2rad(FOV / 2)))


def scale(side):
    return (1.58 - 0.8408) * 2 * np.tan(np.deg2rad((38 if side else 34) / 2)) / FIXED


def redmask(im):
    r, g, b = im.astype(np.int16).transpose(2, 0, 1)
    return ((r > 150) & (r > g * 2) & (r > b * 2)).astype("uint8")


def points(im, side=False):
    mask = redmask(im)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    results = []
    for u, v, w, h, a in stats[1:]:
        if not (29 < w < 62 and 29 < h < 66 and (580 < a < 3000)):
            continue
        x = u + w // 2
        y = v + h // 2
        pos = np.array([x - FIXED / 2, FIXED / 2 - y]) * scale(side) + [0.103 if side else 0, 0]
        if -0.19 < pos[0] < 0.045 and abs(pos[1]) < 0.2:
            results.append((pos, x, y))
    return results


def _fixed_tag(region):
    if region.shape != (11, 11, 3):
        return None
    med = np.median(region, axis=(0, 1))
    if max(med) < 105:
        return "R"
    if min(med) > 195:
        return "G"
    return None


def read(im, side=False):
    result = {}
    for pos, x, y in points(im, side):
        key = _fixed_tag(im[y - 5 : y + 6, x - 5 : x + 6])
        if key:
            if key in result:
                return {}
            result[key] = pos
    return result


def overview(im):
    """Fill the marker holes before reducing the image to binary occupancy."""
    m = redmask(im)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(m, contours, -1, 1, -1)
    return (cv2.resize(m.astype("float32"), (56, 56), interpolation=cv2.INTER_AREA) > 0.5).astype(
        "uint8"
    ) * 255


def signal(old, new, anchor):

    def center(im):
        n, _, stats, centers = cv2.connectedComponentsWithStats(im)
        xy = [
            (c + 0.5 - 28) * [8 * scale(False), -8 * scale(False)]
            for c, s in zip(centers[1:], stats[1:])
            if 11 < s[4] < 65
        ]
        if not xy:
            return None
        return min(xy, key=lambda v: np.linalg.norm(v - anchor))

    a, b = (center(old), center(new))
    m = 120 if a is None or b is None else np.linalg.norm(a - b) * 1000
    return float(min(120, round(m / 10) * 10))


def candidates(mask, memory, target):
    """Order occupied sites by distance to the remembered target, without assigning identity."""
    if mask.shape != (56, 56) or mask.dtype != np.uint8:
        raise ValueError("expected a 56 by 56 occupancy image")
    _, _, areas, mids = cv2.connectedComponentsWithStats(mask)
    result = []
    for mid, box in zip(mids[1:], areas[1:]):
        if not 11 < box[4] < 65:
            continue
        xy = (mid + 0.5 - 28) * [8 * scale(False), -8 * scale(False)]
        if not (-0.19 < xy[0] < 0.045 and abs(xy[1]) < 0.2):
            continue
        ref = min(memory.values(), key=lambda pos: np.linalg.norm(pos - xy))
        if np.linalg.norm(ref - xy) < 0.01:
            xy = ref.copy()
        result.append(xy)
    return sorted(result, key=lambda pos: np.linalg.norm(pos - memory[target]))[:2]


def anchors(first, coarse, target):
    memory = read(first)
    pts = candidates(coarse, memory, target)
    shift = signal(overview(first), coarse, memory[target])
    return (pts, shift)


# Ray-plane intersection using the calibrated wrist pose.
def decode(im, pos, axes):
    if im.shape != (N, N, 3) or im.dtype != np.uint8:
        raise ValueError("invalid wrist image")
    r, g, b = im.astype("int16").transpose(2, 0, 1)
    red = ((r > 140) & (r > g * 2) & (r > b * 2)).astype("uint8")
    contours, h = cv2.findContours(red, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if h is None:
        return {}
    out = {}
    for n, c in enumerate(contours):
        parent = h[0, n, 3]
        if parent < 0:
            continue
        u, v, w, l = cv2.boundingRect(contours[parent])
        if min(u, v, N - u - w, N - v - l) < 2 or not 35 <= min(w, l) <= 110:
            continue
        (x, y), radius = cv2.minEnclosingCircle(c)
        if not 7 < radius < 26 or cv2.contourArea(c) < 0.62 * np.pi * radius**2:
            continue
        ix, iy = (round(x), round(y))
        value = np.median(im[iy - 5 : iy + 6, ix - 5 : ix + 6], axis=(0, 1))
        tag = "R" if value.max() < 120 else "G" if value.min() > 195 else None
        if tag is None:
            continue
        ray = axes @ np.array([(x + 0.5 - N / 2) / F, (N / 2 - y - 0.5) / F, -1.0])
        if ray[2] >= -0.7:
            continue
        xy = (pos + ray * ((0.8408 - pos[2]) / ray[2]))[:2]
        if -0.19 < xy[0] < 0.045 and abs(xy[1]) < 0.2:
            if tag in out:
                return {}
            out[tag] = xy.tolist()
    return out
