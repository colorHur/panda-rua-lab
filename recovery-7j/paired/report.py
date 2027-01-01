"""Recompute the 7J tables from anonymized paired outcomes with Python 3 only."""

import json
import math
from collections import Counter
from pathlib import Path


def check(condition, message):
    if not condition:
        raise ValueError(message)


def percentile(values, fraction):
    """Linear interpolation at (n - 1) * fraction, as in the original audit."""
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    left = int(index)
    return ordered[left] + (index - left) * (ordered[math.ceil(index)] - ordered[left])


def offline(data):
    splits = data["splits"]
    check([splits[k] for k in ("train", "val", "holdout")] ==
          [[36, 360, 937], [8, 80, 219], [6, 60, 170]], "unexpected split")
    check(data["tunable_parameters"] == 49216, "unexpected adapter size")
    check(data["actions"] == dict(zip("ABCDEFGH",
          "SCAN RESET PULSE RECHECK PUSH GRASP TURN ASK".split())), "skill order")
    print("1  离线留出集 · 仅统计有多个合法选项的决策")
    print("   训练、验证、留出起点分别为 360、80、60，训练含 937 个决策。")
    correct, invalid = Counter(), Counter()
    total = active = 0
    for n, legal, target, rule, *scores in data["counts"]:
        check(type(n) is int and n > 0 and len(scores) == 6, "offline row")
        check(legal == "".join(sorted(set(legal))) and set(legal) <= data["actions"].keys()
              and target in set(legal) and rule in set(legal), "invalid action set")
        total += n
        multiple = len(legal) > 1
        if multiple:
            active += n
            correct["rule"] += n * (target == rule)
        for i, model in enumerate(("frozen", "head", "sft")):
            raw, masked = scores[2*i:2*i+2]
            check(raw in data["actions"] and masked in set(legal) and
                  (raw not in legal or raw == masked), "inconsistent masked skill")
            if multiple:
                correct[model] += n * (target == masked)
                invalid[model] += n * (raw not in legal)
    check((total, active) == (170, 157), "incorrect decision count")
    for model, hits, errors in (("frozen", 70, 62), ("head", 127, 23),
                                ("sft", 121, 3), ("rule", 122, None)):
        check(correct[model] == hits, model + " imitation")
        notes = ""
        if errors is not None:
            check(invalid[model] == errors, model + " pre-mask violations")
            notes = f"   掩码前非法首选 {invalid[model]} 次"
        print(f"   {model:<10} 与教师一致 {correct[model]:>3}/{active}"
              f"  {correct[model]/active:5.1%}{notes}")
    print(f"   共 {total} 步，排除 {total-active} 个强制动作。离线一致率与交付率分别计算。")


def panel(data, key, title, racks, per_rack, arms, expected, fallback_totals):
    section = data[key]
    rows = section["rows"]
    check(section["arms"] == arms.split(), key + " arm order")
    count = len(section["arms"])
    ids = {(row["rack"], row["case"]) for row in rows}
    check(len(rows) == len(ids) and ids == {(r+1, j+1) for r in range(racks)
          for j in range(per_rack)}, key + " incomplete pairs")
    for row in rows:
        check(len(row["outcome"]) == len(row["fallbacks"]) == count and
              set(row["outcome"]) <= set("SLA") and
              all(type(x) is int and x >= 0 for x in row["fallbacks"]), key + " row")
    print(f"\n{title} · {racks} 套料架，{len(rows)} 个配对起点")
    print("   方法            按时交付   迟到   求助   规则回退次数")
    for i, arm in enumerate(section["arms"]):
        results = Counter(row["outcome"][i] for row in rows)
        observed = tuple(results[k] for k in "SLA")
        fallbacks = sum(row["fallbacks"][i] for row in rows)
        check(observed == expected[i] and fallbacks == fallback_totals[i], key + " " + arm)
        print(f"   {arm:<15} {results['S']:>4}/{len(rows):<3} {results['L']:>5}"
              f" {results['A']:>6} {fallbacks:>9}")
    return rows


def transitions(rows, reference=0, candidate=1):
    return Counter(row["outcome"][reference] + row["outcome"][candidate] for row in rows)


def paired_change(rows, expected):
    counts = transitions(rows)
    gains, losses = counts["AS"] + counts["LS"], counts["SA"] + counts["SL"]
    check((gains, losses) == expected, "mismatched paired change")
    print(f"   第二组相对第一组新增 {gains} 个按时交付，失去 {losses} 个，"
          f"净变化 {(gains-losses)*100/len(rows):+.2f} 个百分点。")


def summarize(data):
    check(data["format"] == "panda-7j-v1", "unsupported format")
    print("Panda 7J  |  MuJoCo 分拣与故障恢复\n")
    offline(data["offline"])

    closed = panel(data, "closed", "2  八技能选择 · 同起点闭环", 6, 8,
                   "frozen sft rule teacher",
                   [(3, 4, 41), (20, 6, 22), (25, 4, 19), (26, 3, 19)], [42, 20, 0, 0])
    paired_change(closed, (18, 1))
    helped = [sum(r["outcome"][i] == "S" and r["fallbacks"][i] > 0 for r in closed)
              for i in (0, 1)]
    check(helped == [3, 2], "success with fallback")
    print(f"   冻结与微调系统的按时交付中，各有 {helped[0]}、{helped[1]} 单使用过回退。")

    timing = panel(data, "timing", "3  同一微调模型 · 推理计时", 18, 4,
                   "eager graph rule teacher",
                   [(31, 3, 38), (31, 15, 26), (35, 6, 31), (41, 0, 31)], [31, 0, 0, 0])
    for arm, expected in (("eager", (189, 90.08, 119.91)), ("graph", (188, 18.39, 31.77))):
        ms = [v for row in timing for v in row["model_ms"][arm]]
        check(all(math.isfinite(v) and v > 0 for v in ms), "invalid latency")
        p50, p95 = (percentile(ms, p) for p in (0.5, 0.95))
        check((len(ms), round(p50, 2), round(p95, 2)) == expected, arm + " quantiles")
        print(f"   {arm:<10} {len(ms)} 次模型提议，P50 {p50:.2f} ms，P95 {p95:.2f} ms")
    shifts = transitions(timing)
    check(shifts == {"SS": 31, "LL": 3, "AA": 26, "AL": 12}, "timing transitions")
    print(f"   按起点配对，延迟按实际模型调用统计。{shifts['AL']} 单从求助转为迟到交付。")

    first = panel(data, "first_step", "4  首步策略 · 后续共用同一规划器", 18, 8,
                  "sft expected reinforce scan teacher",
                  [(73, 0, 71), (77, 1, 66), (80, 1, 63), (85, 0, 59), (82, 0, 62)],
                  [0] * 5)
    paired_change(first, (5, 1))
    for row in first:
        check(len(row["first"]) == len(row["empty"]) == 5 and
              set(row["first"]) <= {"SCAN", "RESET", "PULSE", "ASK"} and
              row["first"][3] == "SCAN" and set(row["empty"]) <= {0, 1}, "first step")
    empty = [sum(row["empty"][i] for row in first) for i in range(5)]
    check(empty == [1, 1, 1, 2, 1], "empty orders")
    print(f"   固定先扫描的按时交付最多，其中本组共有 {empty[3]} 单发生过空抓。")

    budget = panel(data, "budget", "5  独立起点 · 完工时间门控", 18, 4,
                   "graph estimate margin teacher",
                   [(37, 11, 24), (35, 0, 37), (35, 0, 37), (46, 1, 25)], [0] * 4)
    changes = transitions(budget)
    check(changes == {"SS": 35, "AA": 24, "LA": 11, "SA": 2} and
          transitions(budget, 0, 2) == changes, "gate transitions")
    print(f"   门控将 {changes['LA']} 次迟到交付和 {changes['SA']} 次按时交付改为求助。")

    retry = panel(data, "retry", "6  空抓回撤后 · 模型只选下一步", 12, 3,
                  "base ordinary mixed", [(4, 1, 31), (10, 3, 23), (10, 4, 22)], [0] * 3)
    reset = [r for r in retry if r["latch"] == "reset"]
    hard = [r for r in retry if r["latch"] == "hard"]
    check(len(reset) == len(hard) == 18 and all(r["outcome"] == "AAA" for r in hard),
          "latch subsets")
    check(all(len(r["invalid_first"]) == 3 and set(r["invalid_first"]) <= {0, 1}
              for r in retry), "invalid raw proposal flags")
    recovered = [sum(r["outcome"][i] == "S" for r in reset) for i in range(3)]
    invalid = [sum(r["invalid_first"][i] for r in retry) for i in range(3)]
    check(recovered == [4, 10, 10] and invalid == [10, 1, 0], "recovery checks")
    check(all((r["outcome"][1] == "S") == (r["outcome"][2] == "S") for r in reset),
          "matched successes")
    print("   可复位组按时交付 " + "、".join(f"{v}/18" for v in recovered) +
          "。普通续训与混合示范救回相同起点。")
    print("   另 18 个持续锁止起点均求助。全部 36 个起点中，掩码前非法首选次数依次为 " +
          "、".join(map(str, invalid)) + "。")
    print("\n六组汇总校验通过。脚本复算匿名记录，不重跑仿真、训练或在线计时。")


if __name__ == "__main__":
    source = Path(__file__).resolve().with_name("evidence.json")
    summarize(json.loads(source.read_text(encoding="utf-8")))
