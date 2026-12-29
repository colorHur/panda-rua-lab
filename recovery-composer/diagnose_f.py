"""Measure actuation, counterfactual support and planning disagreement on primary tasks."""

from collections import Counter
import json
import numpy as np
from scipy.spatial.transform import Rotation
from audit_f import prefix, read, check
from design_f import D, POLICIES
from plan_f import Planner, State


def numbers(v):
    if not len(v):
        return dict(n=0)
    q = np.percentile(v, [0, 50, 100])
    return dict(
        n=len(v), minimum=float(q[0]), median=float(q[1]), maximum=float(q[2]), mean=float(np.mean(v))
    )


def measure():
    model = Planner(D / "fit1/model.npz")
    queries = {}
    opportunities = {p: {} for p in POLICIES}
    success = set()
    result = {}
    for p in POLICIES:
        dx, displacement, yaw, grasp, errors, reset, contacts, nodes, changes = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        totals = Counter()
        for i in range(6):
            for j in range(6):
                path = D / f"eval1/w{(i + 2 * j) % 4}/{i}-{j}-{p}"
                r = read(path / "result.json")
                with np.load(path / "trace.npz", allow_pickle=False) as f:
                    z = dict(f)
                events = r["events"]
                for k, e in enumerate(events):
                    o = e["obs"]
                    a = e["chosen"]
                    t, end = e["start"], e["end"]
                    pre = (i, j, prefix(z, t, o["scanned"]), json.dumps(o, sort_keys=True))
                    if len(e["options"]) > 1:
                        if r["success"]:
                            success.add(pre)
                        if a == "ASK":
                            opportunities[p][i, j] = pre
                        if pre not in queries:
                            scores = [model.score(o, pol)[0] for pol in ["one", "multi"]]
                            queries[pre] = tuple(max(q, key=q.get) for q in scores)
                    if e["detail"]:
                        nodes.append(e["detail"]["nodes"])
                        if not e["fallback"] and k + 1 < len(events):
                            predicted = e["detail"]["modal_paths"][a]
                            if len(predicted) > 1:
                                changes.append(int(predicted[1] != events[k + 1]["chosen"]))
                    part = "RGBY".index(r["target"])
                    if a == "PUSH":
                        contacts.append(int(z["pads"][t:end].sum()))
                        displacement.append(
                            float(
                                1000
                                * (z["states"][end, 10 + 7 * part] - z["states"][t, 10 + 7 * part])
                            )
                        )
                        later = events[k + 1 :]
                        if (
                            later
                            and later[0]["chosen"] == "SCAN"
                            and r["target"] in later[0]["found"]
                        ):
                            dx.append(1000 * (later[0]["found"][r["target"]][0] - o["xy"][0]))
                    if a == "RESET":
                        reset.append(e["width"] < 0.055)
                    if a in ("GRASP", "TURN"):
                        indices = np.flatnonzero(z["phases"][t:end] == "grasp")
                        if len(indices):
                            angle = Rotation.from_quat(
                                z["proprio"][t + indices[-1] + 1, 3:7]
                            ).as_euler("xyz", degrees=True)[2]
                            (yaw if a == "TURN" else grasp).append(abs(float(angle)))
                        if e["status"] == "continue":
                            totals["empty"] += 1
                    if a in ("GRASP", "TURN", "PUSH") and (a == "PUSH" or r["delivered"]):
                        est = model.coef[("GRASP", "TURN", "PUSH").index(a)] @ State.read(o).motion()
                        errors.append(abs(float(est) - (end - t)))
                    if a == "SCAN" and r["target"] in e["found"] and not o["pushed"]:
                        if abs(e["found"][r["target"]][1] - o["xy"][1]) > 0.06:
                            totals["changed_row"] += 1
        result[p] = dict(
            push_contact_substeps=numbers(contacts),
            push_actual_mm=numbers(displacement),
            push_scanned_mm=numbers(dx),
            turn_abs_degrees=numbers(yaw),
            straight_abs_degrees=numbers(grasp),
            reset=len(reset),
            cleared=sum(reset),
            empty=totals["empty"],
            relocalized_other_row=totals["changed_row"],
            observed_motion_error_ticks=numbers(errors),
            nodes_visited=numbers(nodes),
            next_actions_compared=len(changes),
            changed_from_modal=sum(changes),
        )
    for p, d in opportunities.items():
        result[p].update(
            optional_asks=len(d), witnessed_avoidable=sum(k in success for k in d.values())
        )
    diff = Counter(a + "->" + b for a, b in queries.values() if a != b)
    check(len(queries) > 0, "no paired opportunities")
    return dict(
        primary=result,
        unique_optional_states=len(queries),
        one_multi_disagreement=sum(diff.values()),
        one_to_multi=dict(sorted(diff.items())),
    )


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2, allow_nan=False))
