"""Build a whitelist-only aggregate from an audited local run. No orders or weights."""
from pathlib import Path
import json
import sys

ARMS = ("raw", "mean", "robust", "point")
PANEL = "n success delivered wrong unsafe request empty_tasks pulses ticks mean_s"
CLOCK = "queries scored timeouts discarded fallbacks changed_tools score_ms calibration_ms control_interval_ms"


def select(data, keys):
    return {k: data[k] for k in keys.split()}


def read(path):
    return json.loads(path.read_text())


def blocks(root):
    """Sum over eight tasks per layout. Never export source IDs, policy traces or rows."""
    groups = {k: [[] for _ in range(6)] for k in ARMS}
    for directory in ("eval1", "ablation1"):
        for path in sorted((root / directory).glob("w*/*/result.json")):
            r = read(path)
            if r["condition"] not in ("plus", "minus", "spike"):
                continue
            a = r["arm"] if directory == "eval1" else "point"
            groups[a][r["i"]].append(r)
    out = []
    for layout in range(6):
        block = {}
        for arm in ARMS:
            rows = groups[arm][layout]
            if len(rows) != 8 or {z["j"] for z in rows} != set(range(8)):
                raise ValueError("unexpected layout size")
            block[arm] = dict(
                n=len(rows),
                success=sum(z["success"] for z in rows),
                wrong=sum(z["wrong"] for z in rows),
                request=sum(z["action"] == "REQUEST" for z in rows),
                empty_tasks=sum(any(e["chosen"] in ("TURN", "GRASP")
                                    and e["status"] == "continue" for e in z["events"]) for z in rows),
                ticks=sum(z["ticks"] - z["decision"] for z in rows),
                absolute_mm=sum(abs(z["estimate"] - z["offsets"][0]) for z in rows),
            )
        out.append(block)
    return out


def aggregate(root):
    def get(name):
        return read(root / (name + ".json"))

    m, ab, f, old = [get(k) for k in ("metrics", "ablation_audit", "fork_audit", "prior_audit")]
    panels = {tag: {a: select(obj, PANEL) for a, obj in arms.items()}
              for tag, arms in m["panels"].items()}
    panels["primary"]["point"] = select(ab["panel"], PANEL)
    stats = {k: select(x, "success request empty_tasks ticks mae_mm different_tool_paths joint_probe")
             for k, x in {**m["paired"], "robust_minus_point": ab["robust_minus_point"]}.items()}
    forks = {}
    for a, summary in f["by_arm"].items():
        z = summary["continuation"]
        forks[a] = select(z, "n matched_decision_prefix matched_commit_prefix success request late_delivery")
        forks[a]["additional_s"] = z["additional_time"]["mean_s"]
    coverage = {}
    for name, item in (("eval", get("eval_audit")["coverage"]),
                       ("stress", get("stress_audit")["coverage"]), ("forks", f),
                       ("prior", old), ("ablation", ab["coverage"])):
        coverage[name] = select(item, "runs physical_steps")
    return dict(
        panels=panels, blocks=blocks(root), paired=stats, calibration=m["calibration"],
        strata={k: {label: {a: select(z, "n success wrong request empty_tasks mean_s calibration")
                            for a, z in arms.items()} for label, arms in tags.items()}
                for k, tags in m["strata"].items()},
        rtc={a: select(z, CLOCK) for a, z in m["rtc"]["primary"].items()},
        stress={delay: dict(panel=select(z, PANEL), rtc=select(m["stress"]["rtc"][delay], CLOCK))
                for delay, z in m["stress"]["panels"].items()},
        counts=coverage, pairing=get("eval_audit")["pairing"],
        guard=get("guard_audit"), forks=forks, history=old["panels"],
        replay=select(get("physics"), "runs exact_runs steps substeps"),
        sensitivity={tag: {a: z["mae_mm"] for a, z in arms.items()}
                     for tag, arms in get("supplement")["panels"].items()},
    )


if __name__ == "__main__":
    print(json.dumps(aggregate(Path(sys.argv[1])), allow_nan=False, indent=2))
