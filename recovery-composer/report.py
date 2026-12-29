"""Print and check the published table with the Python standard library only."""

from pathlib import Path
import json
import sys

NAMES = {"rule": "Strong rule", "one": "One step", "multi": "Multi step"}


def table(title, rows, n):
    print("\n" + title)
    print("Policy            On time     Delivered   Wrong    Request    Occupied")
    for p, label in NAMES.items():
        r = rows[p]
        if (
            r["n"] != n
            or r["success"] > r["delivered"]
            or r["success"] + r["late_delivery"] > r["delivered"]
            or r["request"] + r["stop"] + r["delivered"] > n
            or r["mean_s"] != r["ticks"] / n / 20
        ):
            raise ValueError("inconsistent outcome or duration")
        print(
            f"{label:<17} {r['success']:>2}/{n:<3}      {r['delivered']:>2}/{n:<3}      "
            f"{r['wrong']:>2}/{n:<3}    {r['request']:>2}/{n:<3}    {r['mean_s']:>6.3f}s"
        )


def report(main, twins):
    rows = main["panels"]["primary"]
    table("Primary in-stock faults", rows, 36)
    for k, v in main["paired"].items():
        a, b = k.split("_minus_")
        for field, scale in [("success", 100), ("request", 100), ("ticks", 0.05)]:
            gap = (rows[a][field] - rows[b][field]) * scale / 36
            if abs(gap - v[field]["delta"]) > 1e-9:
                raise ValueError("invalid pair delta")
    print("\nControl passes (normal, stockout)")
    for p, label in NAMES.items():
        print(label, *(str(main["panels"][c][p]["success"]) + "/6" for c in ["normal", "stockout"]))
    print("\nMulti-step RTC (delay, on time, discarded / queries)")
    for delay in ("0", "90", "260"):
        r = main["stress"]["panels"][delay]
        c = main["stress"]["rtc"][delay]
        if c["timeouts"] != c["discarded"] or c["fallbacks"] != c["discarded"]:
            raise ValueError("unaccounted timeout or error")
        print(f"{delay:>3} ms   {r['success']}/12   {c['discarded']}/{c['queries']}")
    for arm in ("brief", "reset"):
        table("Separate matched test / " + arm, twins["panels"][arm], 12)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main = json.loads(Path(__file__).with_name("evidence.json").read_text())
        twins = main["twins"]
    elif len(sys.argv) == 3:
        main, twins = [json.loads(Path(s).read_text()) for s in sys.argv[1:]]
    else:
        raise SystemExit("Use no arguments, or metrics.json twins_metrics.json")
    report(main, twins)
