"""Make a single aggregate-only SVG from a 7I summary using the standard library."""

import argparse
import json
import math
from html import escape
from pathlib import Path

from report_i import ARMS, HZ, LABELS, table

INK = "#142D42"
MUTED = "#485F72"
RULE = "#D6E2E9"
COLOR = {"h": "#805536", "fixed": "#325EAC", "adaptive": "#007564"}
W, H = 1500, 1220


def render(m):
    # Validate the shared integer denominators and RTC totals before drawing.
    table(m)
    main = m["panels"]["primary"]
    common = m["common_first"]["primary"]
    coverage = m["coverage"]
    n = coverage["primary_orders"]
    delay_n = coverage["stress_orders_per_arm"]
    if not all(main[a]["n"] == n for a in ARMS):
        raise ValueError("unequal main panel sizes")
    s = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img">',
        "<title>7I 主动诊断与在线校准的配对结果</title>",
        "<desc>主批任务表现、两种不同偏差的恢复情况、共同首次探测的估计误差与工具调度压力测试。</desc>",
        '<g font-family="Noto Sans CJK SC, Microsoft YaHei, PingFang SC, sans-serif">',
    ]

    def txt(x, y, v, size=22, c=INK, b=False, anchor="start"):
        s.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" text-anchor="{anchor}" font-weight="{700 if b else 400}">{escape(str(v))}</text>'
        )

    def mid(x, y, v, *args):
        txt(x, y, v, *args, anchor="middle")

    def end(x, y, v, *args):
        txt(x, y, v, *args, anchor="end")

    def box(x, y, w, h, c, r=0):
        if not math.isfinite(w) or w < 0:
            raise ValueError("invalid bar dimension")
        s.append(
            f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="{r}" fill="{c}"/>'
        )

    def dot(x, y, r, c):
        s.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')

    def title(x, y, num, label):
        txt(x, y, num, 21, COLOR["adaptive"], True)
        txt(x + 49, y, label, 26, INK, True)

    def thinbar(x, y, value, span, limit, color, height=15):
        box(x, y, span, height, "#E9EFF3", 3)
        box(x, y, span * value / limit, height, color, 3)

    def count(k, name):
        return m["strata"]["condition"][k][name]

    box(0, 0, W, H, "#F0F5F7")
    txt(
        53,
        51,
        "RECOVERY LAB     /     7I      ·      PANDA   ×   MUJOCO",
        20,
        COLOR["adaptive"],
        True,
    )
    end(
        1448,
        51,
        f"{coverage['layouts']} 个新物理布局     /     {n} 个故障订单     /     3 种策略",
        21,
        MUTED,
        True,
    )
    txt(51, 116, "传感器漂移与偏差反向下，何时值得复测？", 44, INK, True)
    txt(
        54,
        163,
        "主批每单从相同初态运行三次。复测计入停驻和调度等待。自适应策略可以拒绝新估计。",
        23,
        MUTED,
    )

    box(36, 194, 1428, 334, "white", 17)
    title(67, 246, "01", "按时安全恢复与介入代价")
    end(1432, 246, "空抓、求助和复测按订单去重，可相互重叠", 20, MUTED)
    txt(68, 293, "策略", 21, MUTED)
    txt(278, 293, "按时恢复  /  全部订单", 21, MUTED)
    for x, v in zip(
        (786, 916, 1046, 1176, 1350), ("误发", "空抓", "求助", "复测", "平均占用")
    ):
        mid(x, 293, v, 21, MUTED)
    box(68, 310, 1364, 2, RULE)
    for i, a in enumerate(ARMS):
        row = main[a]
        y = 355 + 68 * i
        if a == "adaptive":
            box(53, y - 41, 1394, 61, "#EAF7F4", 9)
        txt(68, y, LABELS[a], 25, COLOR[a], True)
        thinbar(278, y - 22, row["success"], 239, n, COLOR[a], 20)
        txt(538, y, f"{row['success']}/{n}", 24, INK, True)
        end(704, y, f"{row['success'] / n:.1%}", 22, COLOR[a], True)
        for x, k in zip(
            (786, 916, 1046, 1176), ("wrong", "empty_tasks", "request", "recheck_tasks")
        ):
            mid(x, y, row[k], 25, INK, a == "adaptive")
        mid(1350, y, f"{row['ticks'] / n / HZ:.2f} s", 25, INK, a == "adaptive")

    box(36, 548, 703, 321, "white", 17)
    title(67, 599, "02", "按偏差类型分组的恢复数")
    txt(68, 643, "策略", 21, MUTED)
    for j, (key, label) in enumerate((("drift", "随机漂移"), ("reverse", "偏差反向"))):
        denom = count(key, "h")["n"]
        mid(344 + 239 * j, 643, f"{label} · {denom} 单", 21, MUTED)
    box(68, 661, 637, 2, RULE)
    for i, a in enumerate(ARMS):
        y = 707 + 59 * i
        txt(68, y, LABELS[a], 23, COLOR[a], True)
        for j, key in enumerate(("drift", "reverse")):
            row = count(key, a)
            x = 243 + 239 * j
            thinbar(x, y - 18, row["success"], 150, row["n"], COLOR[a])
            end(x + 192, y, row["success"], 23, INK, True)

    box(759, 548, 705, 321, "white", 17)
    title(790, 599, "03", "首次探测的偏移估计误差")
    txt(
        790,
        643,
        f"三组首探测轨迹一致的 {common['n']} 单  ·  复测决策后  ·  MAE / mm",
        20,
        MUTED,
    )
    box(790, 661, 642, 2, RULE)
    bounds = [common["arms"][a]["after_mae_mm"] for a in ARMS]
    upper = max([1] + [math.ceil(v) for v in bounds if v is not None])
    for i, (a, v) in enumerate(zip(ARMS, bounds)):
        y = 707 + 59 * i
        txt(790, y, LABELS[a], 23, COLOR[a], True)
        if v is not None:
            thinbar(967, y - 18, v, 362, upper, COLOR[a])
        end(1423, y, "—" if v is None else f"{v:.2f}", 23, INK, True)

    box(36, 889, 1428, 252, "white", 17)
    title(67, 938, "04", "RTC 压力测试")
    end(
        1432,
        938,
        f"每组复用 {delay_n} 个订单。分母分别为订单数与工具请求数。",
        20,
        MUTED,
    )
    txt(68, 988, "附加延迟", 21, MUTED)
    for j, a in enumerate(ARMS):
        x = 447 + 394 * j
        mid(x, 988, f"{LABELS[a]}    按时 / 超时回退", 20, COLOR[a], True)
    box(68, 1003, 1364, 2, RULE)
    for i, d in enumerate(("0", "90", "260")):
        y = 1041 + 39 * i
        txt(68, y, f"{d} ms", 22, INK, True)
        for j, a in enumerate(ARMS):
            x = 447 + 394 * j
            arm = m["stress"][d]["panels"][a]
            c = m["stress"][d]["rtc"][a]
            end(x - 25, y, f"{arm['success']}/{arm['n']}", 22, INK, True)
            dot(x, y - 8, 2.6, "#9BAFBA")
            txt(x + 25, y, f"{c['timeouts']}/{c['queries']}", 22, MUTED)
    txt(
        53,
        1190,
        "占用从自检结束算到交付或退出。提前求助可能缩短均值。偏移误差以探测时的真实偏移为基准，未复测或拒绝更新时沿用原估计。",
        21,
        MUTED,
    )
    s.append("</g></svg>")
    return "\n".join(s) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path, nargs="?", default=Path("metrics.json"))
    ap.add_argument("output", type=Path, nargs="?", default=Path("results.svg"))
    args = ap.parse_args()
    args.output.write_text(
        render(json.loads(args.input.read_text(encoding="utf8"))), encoding="utf8"
    )
