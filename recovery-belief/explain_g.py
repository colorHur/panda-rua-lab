"""Decision-level diagnostics. Aggregates only. Requires the complete primary batch."""

import json
import math
from collections import Counter
from design_g import D, evaluation
from audit_f import read, check
from report_f import quantiles


def entropy(prob):
    return -sum(p * math.log2(p) for p in prob if p)


def summarize():
    events = []
    orders = []
    for c in evaluation():
        i, j = c["i"], c["j"]
        if j >= 8:
            continue
        path = D / f"eval1/w{(i + 2 * j) % 4}/{i}-{j}-active/result.json"
        r = read(path)
        check(all(r[k] == v for k, v in c.items()), "wrong task")
        es = r["events"]
        orders.append(es)
        for k, e in enumerate(es):
            if e["fallback"] or "PULSE" not in e["values"]:
                continue
            v = e["detail"]["voi"]
            take = e["chosen"] == "PULSE"
            other = max((a for a in e["values"] if a != "PULSE"), key=e["values"].get)
            check(take == (v["net"] > 0) or abs(v["net"]) < 1e-10, "inconsistent action value")
            after = None
            if take and k + 1 < len(es):
                h = es[k + 1]
                check(
                    h["signals"] == e["signals"] + [e["pulse"]["bin"]], "invalid sensor provenance"
                )
                if "belief" in h["detail"] and not h["fallback"]:
                    after = h["detail"]["belief"]
            events.append(
                dict(
                    take=take,
                    other=other,
                    info=v["information_gain"],
                    net=v["net"],
                    before=e["detail"]["belief"],
                    after=after,
                    y=None if not take else e["pulse"]["bin"],
                    seq=len(e["signals"]),
                    duration=e["end"] - e["start"],
                    remaining=e["obs"]["remaining"],
                )
            )

    def segment(items):
        return dict(
            n=len(items),
            net=quantiles(a["net"] for a in items),
            information=quantiles(a["info"] for a in items),
            remaining=quantiles(a["remaining"] for a in items),
            best_other=dict(sorted(Counter(a["other"] for a in items).items())),
        )

    def pulse(items):
        issued = [a for a in items if a["take"]]
        known = [a for a in issued if a["after"] is not None]
        reduction = [entropy(a["before"]) - entropy(a["after"]) for a in known]
        return dict(
            available=len(items),
            issued=segment(issued),
            skipped=segment([a for a in items if not a["take"]]),
            measured_ticks=sum(a["duration"] for a in issued),
            entropy_drop_bits=quantiles(reduction),
            increased_uncertainty=sum(x < 0 for x in reduction),
            ready_by_bin={
                str(y): quantiles(a["after"][0] for a in known if a["y"] == y) for y in range(3)
            },
        )

    n = len(orders)
    check(n == 48, "coverage")
    return dict(
        orders=n,
        first=pulse([a for a in events if not a["seq"]]),
        second=pulse([a for a in events if a["seq"]]),
        queried_orders=sum(any(e["chosen"] == "PULSE" for e in es) for es in orders),
        next_tool=dict(
            sorted(
                Counter(
                    es[k + 1]["chosen"]
                    for es in orders
                    for k, e in enumerate(es[:-1])
                    if e["chosen"] == "PULSE"
                ).items()
            )
        ),
    )


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2, allow_nan=False))
