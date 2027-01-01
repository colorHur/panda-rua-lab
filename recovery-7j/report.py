"""Read only anonymous counts. No dependencies beyond the Python standard library."""
from pathlib import Path
import json
import math


ROOT = Path(__file__).resolve().parent
END = ("success", "late", "asks")
PANELS = {
    "guard": ("校准回执", 48, 64, ("h", "fixed", "guard_fixed", "adaptive", "guard_adaptive")),
    "supervision": ("八技能监督微调", 48, 60, ("teacher", "rule", "frozen", "sft")),
    "speed": ("推理时延", 72, 108, ("teacher", "rule", "fresh", "graph")),
    "finish": ("完工预算", 72, 72, ("teacher", "graph", "estimate", "bound")),
    "reward": ("首步回报", 144, 144, ("teacher", "scan_start", "sft_start", "exact_start", "sampled_start")),
    "recovery": ("空抓后第一步", 36, 36, ("base", "A", "B")),
}
PAIRS = {
    "guard": {("fixed", "guard_fixed"), ("adaptive", "guard_adaptive")},
    "supervision": {("frozen", "sft")},
    "speed": {("fresh", "graph")},
    "finish": {("graph", "estimate")},
    "reward": {("sft_start", "exact_start"), ("sft_start", "sampled_start")},
    "recovery": {("base", "B"), ("A", "B")},
}


def check(condition, what):
    if not condition:
        raise ValueError(what)


def counts(values):
    return all(type(v) is int and v >= 0 for v in values)


def change(matrix):
    """Rows are the reference outcomes. Columns are the new outcomes."""
    wins = matrix[1][0] + matrix[2][0]
    losses = matrix[0][1] + matrix[0][2]
    return wins, losses


def validate(data):
    check(data["schema"] == 1 and tuple(data["outcomes"]) == END, "outcome order")
    check(data["panels"].keys() == PANELS.keys(), "panel coverage")
    for name, (_, n, total, methods) in PANELS.items():
        group = data["panels"][name]
        arms = group["arms"]
        check(set(arms) == set(methods) and group["orders"] == n and
              group["runs_including_controls"] == total * len(methods), name + " denominator")
        for arm, r in arms.items():
            check(counts(v for k,v in r.items() if not k.endswith("_ms")), "invalid count")
            check(sum(r[k] for k in END) == n, arm + " outcome total")
            check(r["unsafe"] <= n and r.get("successes_with_fallback", 0) <= r["success"],
                  arm + " event total")
            if name == "recovery":
                check(r["resettable"] == r["jammed"] == n//2 and
                      r["rescued"] == r["success"] <= r["resettable"] and
                      r["safe_handoffs"] <= min(r["jammed"], r["asks"]), arm + " strata")
            if name == "guard":
                check(r["clock_vetoes"] <= r["protected"] <= r["checks"], arm + " receipts")
            if name == "speed" and arm in ("fresh","graph"):
                check(0 < r["p50_ms"] <= r["p95_ms"] and math.isfinite(r["p95_ms"]), "latency")
        pairs = group["transitions"]
        check(len(pairs) == len(PAIRS[name]) and
              {(p["before"],p["after"]) for p in pairs} == PAIRS[name], name + " pairs")
        for p in pairs:
            old, new = arms[p["before"]], arms[p["after"]]
            m = p["counts"]
            check(len(m) == 3 and all(len(row) == 3 and counts(row) for row in m), "matrix shape")
            check(list(map(sum, m)) == [old[k] for k in END] and
                  list(map(sum, zip(*m))) == [new[k] for k in END], "inconsistent pair margins")
    check(data["matched"] == data["panels"]["recovery"]["runs_including_controls"], "matched paths")
    check(set(data["selection"]) == {"base", "A", "B", "threshold"}, "selection methods")
    for row in data["selection"].values():
        check(counts(row.values()) and row["covered"] == 72 and
              max(row["agree"], row["invalid"], row["success"]+row["late"]) <= 72, "lookup coverage")
    for key, n in (("train",288), ("val",96), ("holdout",144)):
        check(data["branches"][key] == {"starts":n, "runs":4*n}, "branch coverage")
    for key, n in (("train",144), ("val",48)):
        r = data["recovery_examples"][key]
        check(set(r) == {"ASK","RESET"} and counts(r.values()) and sum(r.values()) == n, "remedy labels")
    held = data["imitation"]
    check(max(held["single_correct"],held["batch_correct"]) <= held["choices"] <=
          data["demos"]["holdout"]["decisions"], "teacher agreement")
    check(data["prior_asks"] <= data["prior_misses"] <= data["demos"]["train"]["decisions"],
          "training coverage")
    return data


def load():
    return validate(json.loads((ROOT/"evidence.json").read_text(encoding="utf-8")))


def report(data):
    print("按时交付 / 迟到 / 求助，分母为该组的配对故障起点")
    for name, (title, n, _, methods) in PANELS.items():
        panel = data["panels"][name]
        print(f"\n{title} · {n} 个起点")
        for arm in methods:
            r = panel["arms"][arm]
            print(f"  {arm:<17} {r['success']:>3} / {r['late']:>3} / {r['asks']:>3}"
                  f"    交付率 {r['success']/n:5.1%}")
            if "p50_ms" in r:
                print(f"    提案耗时 P50 {r['p50_ms']:.2f} ms，P95 {r['p95_ms']:.2f} ms")
            if "resettable" in r:
                print(f"    可复位时救回 {r['rescued']}/{r['resettable']}，"
                      f"持续锁止时安全求助 {r['safe_handoffs']}/{r['jammed']}")
        for pair in panel["transitions"]:
            matrix = pair["counts"]
            wins, losses = change(matrix)
            print(f"  {pair['before']} → {pair['after']}    新增 {wins}，丢失 {losses}，"
                  f"全组变化 {100*(wins-losses)/n:+.2f} 个百分点")
            if name in ("speed","finish"):
                print(f"    求助转迟到 {matrix[2][1]}，迟到转求助 {matrix[1][2]}，"
                      f"按时转求助 {matrix[0][2]}")
    demos, held = data["demos"], data["imitation"]
    print(f"\n教师示范 {sum(x['episodes'] for x in demos.values())} 单，"
          f"训练集 {demos['train']['decisions']} 条决策样本，"
          f"逐条推理与教师一致 {held['single_correct']}/{held['choices']} 个多选步")
    print(f"首步干预 {sum(x['runs'] for x in data['branches'].values())} 条仿真分支")
    print("空抓后的离线选择 · 72 个起点，含上述 36 个起点")
    for arm, r in data["selection"].items():
        print(f"  {arm:<10} 一致 {r['agree']}，非法首选 {r['invalid']}，"
              f"查表交付 {r['success']}，迟到 {r['late']}")


if __name__ == "__main__":
    report(load())
