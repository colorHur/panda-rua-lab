"""Run standalone with python -m unittest test_report_f. All inputs are synthetic."""

import copy
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile, ZIP_DEFLATED

import report_f as report


def fixture_archive(field="none", pos=0):
    """Build a small, valid NPY v1 prefix fixture with no numerical dependency."""
    buf = BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as z:
        for k in (
            "states",
            "proprio",
            "enc",
            "requested",
            "actions",
            "initial_rgb",
            "overview",
            "external",
        ):
            data = bytearray(30)
            if k == field:
                data[pos] = 1
            header = repr({"descr": "|u1", "fortran_order": False, "shape": (30, 1)}).encode()
            header += b" " * (-(len(header) + 11) % 64) + b"\n"
            z.writestr(
                k + ".npy", b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header + data
            )
    return buf.getvalue()


def event(seq, tool, start, delay, previous, rule, force=False):
    remaining = 200 - start + 3
    link = delay + 1
    cap = 1 if previous else 4
    wait = min(cap, 1 + link // 50)
    begin = seq * 1_000_000_000
    pub = begin + link * 1_000_000
    timeout = link > 50 * cap
    poll = begin + wait * 50_000_000
    ticks = [begin + k * 50_000_000 for k in range(wait)]
    options = ["ASK"] if force else list(dict.fromkeys((tool, "RESET", "ASK")))
    proposal = "RESET" if timeout and tool == "ASK" and not force else tool
    values = {} if rule or force else {v: int(v == proposal) for v in options}
    return dict(
        start=start,
        end=start + wait + 1,
        chosen=tool,
        reply=proposal,
        options=options,
        values=values,
        detail={},
        generation=seq,
        previous_timeout=previous,
        mode="dynamic",
        delay_ms=delay,
        remaining=remaining,
        obs={"remaining": remaining},
        reserve=10,
        slack_ticks=remaining - 11,
        guard_ticks=1,
        limit=cap,
        control_thread=1,
        worker_thread=2,
        request_ns=begin,
        deadline_ns=begin + cap * 50_000_000,
        worker_start_ns=begin,
        worker_end_ns=pub,
        predict_end_ns=begin + 1_000_000,
        decision_ns=poll,
        return_ns=poll,
        ticks=wait,
        tick_ns=ticks,
        tick_intervals_ms=[50.0] * (wait - 1),
        tick_cost_ms=[1.0] * wait,
        expired=timeout,
        timeout=timeout,
        fallback=timeout,
        discarded=timeout,
        error=None,
        reason="timeout" if timeout else "model",
        predict_ms=1.0,
        latency_ms=link,
        wait_ms=wait * 50,
        total_ms=wait * 50,
        fallback_ms=0,
    )


def row(i, j, policy, delay):
    if j == 7:
        path = ["SCAN", "ASK"]
    elif j == 6:
        path = ["GRASP"]
    elif delay == 260:
        path = ["SCAN", "ASK"]
    elif policy == "rule" and j == 0:
        path = ["ASK"]
    elif policy == "one" and j in (0, 1):
        path = ["TURN", "ASK"]
    else:
        path = ["RESET", "PUSH", "SCAN", "GRASP"]
    es = []
    t = 3
    for seq, tool in enumerate(path, 1):
        previous = bool(es and es[-1]["timeout"])
        e = event(seq, tool, t, delay, previous, policy == "rule", j == 7 and tool == "ASK")
        es.append(e)
        t = e["end"]
    request = path[-1] == "ASK"
    guard = j == 5 and i == 5
    return dict(
        i=i,
        j=j,
        policy=policy,
        delay=delay,
        mode="dynamic",
        seed=10 * i + j,
        split="test",
        layout=str(i),
        rack=[i],
        fences=[j],
        case="stockout" if j == 7 else "steady",
        target="R",
        speed=0.01,
        start=-0.1,
        budget=200,
        initial=2,
        decision=3,
        ticks=t,
        latch="none" if j >= 6 else "brief",
        kind=j % 3,
        action="REQUEST" if request else "SHIP",
        reason="unconfirmed" if request else "complete",
        absent=j == 7,
        delivered=not request,
        guard=guard,
        wrong=False,
        wrong_pick=False,
        contact=False,
        drop=False,
        late=False,
        success=(not request or j == 7) and not guard,
        events=es,
    )


def matrix(path):
    main, stress = path / "main", path / "stress"
    data = fixture_archive()
    for i in range(6):
        for j in range(8):
            settings = [(p, 0) for p in ("rule", "one", "multi")]
            if j < 2:
                settings += [("multi", 90), ("multi", 260)]
            for policy, delay in settings:
                folder = (stress if delay else main) / f"w{(i + 2 * j) % 4}"
                dest = folder / (f"{i}-{j}-{policy}" + (f"-{delay}" if delay else ""))
                dest.mkdir(parents=True)
                (dest / "result.json").write_text(json.dumps(row(i, j, policy, delay)))
                (dest / "trace.npz").write_bytes(data)
    return main, stress


class ReportTests(unittest.TestCase):
    def test_entire_cli_with_local_fixtures(self):
        with tempfile.TemporaryDirectory() as tmp:
            main, stress = matrix(Path(tmp))
            result = json.loads(
                subprocess.check_output(
                    [sys.executable, "-B", report.__file__, str(main), str(stress)]
                )
            )
        self.assertEqual(result["coverage"]["runs"], 168)
        self.assertEqual(result["coverage"]["matched_initial_states"], 48)
        primary = result["panels"]["primary"]
        self.assertEqual(primary["multi"]["n"], 36)
        self.assertEqual(primary["multi"]["success"], 35)
        self.assertEqual(primary["multi"]["guard"], 1)
        self.assertEqual(primary["multi"]["contact"], 0)
        self.assertEqual(primary["multi"]["ordered_pairs"]["RESET -> GRASP"], 36)
        self.assertEqual(primary["one"]["requests_by_type"]["after_grasp"], 12)
        self.assertEqual(primary["rule"]["requests_by_type"]["optional"], 6)
        self.assertEqual(result["panels"]["stockout"]["multi"]["requests_by_type"]["only_choice"], 6)
        self.assertEqual(result["panels"]["normal"]["multi"]["success"], 6)
        comp = result["paired"]["multi_minus_rule"]
        self.assertEqual(comp["success"]["ci95"], [100 / 6, 100 / 6])
        self.assertEqual(comp["success"]["higher"], 6)
        self.assertEqual(comp["resamples"], 46656)
        self.assertEqual(comp["both_delivered"], {"n": 30, "delta_s": 0.0})
        self.assertEqual(result["paired"]["multi_minus_one"]["success"]["higher"], 12)
        self.assertEqual(result["paired"]["one_minus_rule"]["success"]["lower"], 6)
        clocks = result["stress"]["rtc"]
        self.assertEqual(result["rtc"]["rule"]["scored"], 0)
        self.assertEqual(result["rtc"]["rule"]["score_ms"]["n"], 0)
        self.assertGreater(result["rtc"]["multi"]["scored"], 0)
        self.assertIsNone(clocks["0"]["observed_hz"])
        self.assertEqual(clocks["90"]["observed_hz"], 20.0)
        self.assertEqual(clocks["260"]["expired"], 24)
        self.assertEqual(clocks["260"]["changed_tools"], 12)
        self.assertEqual(clocks["260"]["after_timeout_limits"], {"1": 12})
        self.assertEqual(result["stress"]["paired"]["260_minus_0"]["success"]["lower"], 12)

    def test_missing_and_unmatched_stress(self):
        with tempfile.TemporaryDirectory() as tmp:
            main, stress = matrix(Path(tmp))
            p = stress / "w0" / "0-0-multi-90"
            (p / "trace.npz").write_bytes(fixture_archive("states", 3))
            with self.assertRaisesRegex(ValueError, "unmatched task"):
                report.load(main, stress)
            (p / "result.json").unlink()
            with self.assertRaisesRegex(ValueError, "missing 1"):
                report.load(main, stress)

    def test_alignment_at_the_fork(self):
        before = report.prefix(BytesIO(fixture_archive()), 3)
        for name, k, expected in (
            ("states", 3, False),
            ("proprio", 4, True),
            ("actions", 2, False),
            ("requested", 3, True),
            ("external", 18, False),
        ):
            current = report.prefix(BytesIO(fixture_archive(name, k)), 3)
            self.assertEqual(before == current, expected)

    def test_corrupt_timing_is_not_silently_counted(self):
        reference = row(0, 0, "multi", 260)
        report.check_clock(reference)
        for k, v in [
            ("worker_thread", 1),
            ("reply", "BAD"),
            ("timeout", False),
            ("deadline_ns", 123),
            ("tick_intervals_ms", [51.0, 50.0, 50.0]),
            ("generation", 3),
            ("values", {}),
            ("wait_ms", 40.0),
            ("remaining", 1),
            ("delay_ms", 0),
        ]:
            r = copy.deepcopy(reference)
            r["events"][0][k] = v
            with self.subTest(k=k), self.assertRaises(ValueError):
                report.check_clock(r)

    def test_unbalanced_or_missing_pairs(self):
        self.assertEqual(report.interval([-1, 0, 1], 2, 100), [-50.0, 50.0])
        with self.assertRaisesRegex(ValueError, "missing pair"):
            report.pair({(0, 0): {}}, {(0, 1): {}})
        cases = {(0, 0): {}, (0, 1): {}, (1, 0): {}}
        with self.assertRaisesRegex(ValueError, "inconsistent layout"):
            report.pair(cases, cases)

    def test_repeated_tools_and_no_auto_ask_inference(self):
        order = row(1, 1, "multi", 0)
        order["events"] *= 2
        single = report.stats([order])
        self.assertEqual(single["ordered_pairs"]["RESET -> PUSH"], 1)
        self.assertEqual(single["tools"]["RESET"], 2)
        self.assertEqual(single["tasks_using"]["RESET"], 1)
        self.assertEqual(single["requests_by_type"]["optional"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
