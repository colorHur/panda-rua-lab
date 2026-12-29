"""Compare 7G baseline outputs to unmodified 7F routines at every observed decision."""

import json
from collections import Counter
from shared_g import D
from audit_f import read, check
from plan_f import Planner
from memory_f import options, rule
from design_g import evaluation
from probe_g import sanitize
from policy_g import Policy


def compare():
    old = Planner(D / "legacy/model.npz")
    new = Policy()
    counts = Counter()
    for c in evaluation():
        i, j = c["i"], c["j"]
        for p in ("multi", "rule"):
            r = read(D / f"eval1/w{(i + 2 * j) % 4}/{i}-{j}-{p}/result.json")
            check(r["policy"] == p and all(c[k] == r[k] for k in c), "wrong source")
            for e in r["events"]:
                o = e["obs"]
                masked = sanitize(o, [])
                check(
                    e["options"] == options(o) and e["signals"] == [], "changed admissible actions"
                )
                check(rule(o) == rule(masked), "action changed after hand suppression")
                if p == "multi" and len(options(o)) > 1:
                    q, detail = old.score(o, "multi")
                    check((q, detail) == new.score(masked, [], "multi"), "7F score mismatch")
                    check(q == e["values"] and detail == e["detail"], "archive mismatch")
                    prediction = max(q, key=q.get)
                    counts["scored"] += 1
                else:
                    prediction = rule(o)
                check(
                    e["reply"] == prediction
                    and e["chosen"] == (rule(o) if e["fallback"] else prediction),
                    "unexpected change in cue or control",
                )
                counts[p] += 1
    return dict(counts)


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
