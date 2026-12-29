"""Allowlisted aggregate export. No per-order observations, identifiers or weights."""

import json
from pathlib import Path
from report_i import table
from chart_i import render

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def public():
    out = read("metrics")
    mask = read("mask_audit")
    motion = read("physics")
    out["timing"] = read("timing")
    out["ablation"] = {
        k: mask[k] for k in ("panels", "pairing", "adaptive_minus_masked", "rtc")
    }
    out["training"] = {}
    for name in ("fit1", "masked_fit"):
        history = read(name + "/history")
        out["training"][name] = {
            k: history[k]
            for k in (
                "sources",
                "train",
                "draws",
                "validation",
                "selection",
                "validation_proxy",
                "price",
            )
        }
    audits = {}
    for stage in ("eval", "stress"):
        data = read(stage + "_audit")
        if data["partial"]:
            raise ValueError("incomplete audit")
        audits[stage] = {
            k: data[k]
            for k in ("pairing", "scenes", "checks", "recheck_ticks", "design")
        }
        audits[stage]["physical"] = {
            k: data["coverage"][k]
            for k in (
                "runs",
                "physical_steps",
                "substeps",
                "decisions",
                "max_requested_error",
                "max_actions_error",
                "wrong",
                "contact",
                "guard",
                "wrong_pick",
                "drop",
            )
        }
        if stage == "stress":
            audits[stage]["with_zero_delay"] = data["with_zero_delay"]
    audits["replay"] = {
        k: motion[k] for k in ("runs", "exact_runs", "steps", "substeps", "channels")
    }
    out["audit"] = audits
    table(out)
    render(out)
    return out


if __name__ == "__main__":
    print(json.dumps(public(), allow_nan=False, indent=2, ensure_ascii=False))
