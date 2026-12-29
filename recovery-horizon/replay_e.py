"""Reintegrate requested controls. Actuator and shutter faults run again on the physics clock."""

import json
import sys

from bridge_e import Bench, N, env_id, np
from design_e import D


def replay(c, path):
    r = json.loads((path / "result.json").read_text())
    with np.load(path / "trace.npz", allow_pickle=False) as f:
        x = {k: f[k] for k in f.files}
    assert (
        env_id(c)["scene"] == json.loads((path.parent / f"{r['i']}-env.json").read_text())["scene"]
    )
    c.setup(r, r["case"])
    assert c.n == r["decision"]
    c.cover(r["closed"])
    views = []
    poses = []
    axes = []
    stamps = {e["end"] for e in r["events"] if e["photo"] is not None}
    for i in range(c.n, r["ticks"]):
        c.send(x["requested"][i], str(x["phases"][i]))
        if c.n == r["decision"] + 5:
            c.pictures["full"] = c.photo()
        if c.n == r["decision"] + 15:
            c.pictures["side"] = c.photo(True)
        if c.n in stamps:
            im, p, Q = c.snap()
            views.append(im)
            poses.append(p)
            axes.append(Q)
    y = c.arrays()
    y.update(
        wrist=np.asarray(views, dtype="uint8").reshape(-1, N, N, 3),
        poses=np.array(poses).reshape(-1, 3),
        axes=np.array(axes).reshape(-1, 3, 3),
    )
    assert set(x) == set(y)
    for key, arr in y.items():
        np.testing.assert_array_equal(arr, x[key], err_msg=key)
    print(
        json.dumps(dict(run=path.name, steps=c.n, shots=len(views), matched_arrays=len(y))),
        flush=True,
    )


if __name__ == "__main__":
    paths = [D / a for a in sys.argv[1:]]
    c = None
    prev = None
    try:
        for path in paths:
            rack = json.loads((path / "result.json").read_text())["rack"]
            if rack != prev:
                if c is not None:
                    c.close()
                c = Bench(rack)
                prev = rack
            replay(c, path)
    finally:
        if c is not None:
            c.close()
