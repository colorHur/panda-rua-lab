"""One sorting decision, in pure Python. The CLI uses only synthetic scores.

The model supplies eight logits. Only first-action training has a four-way
return table. Gradients here are with respect to logits, before LoRA backprop.
"""
from math import exp, fsum, isfinite, log
from random import choices
from typing import NamedTuple

TOOLS = ("SCAN", "RESET", "PULSE", "RECHECK", "PUSH", "GRASP", "TURN", "ASK")
FIRST = ("RESET", "SCAN", "PULSE", "ASK")  # return-table order, not tie order


def legal_tools(*, history, verified, zone, alarm, tested, attempts, pushed, missing):
    """Public memory only. The geometric controller provides the current zone."""
    if missing or attempts >= 2 or (tested and alarm) or len(history) >= 7:
        return ("ASK",)
    allowed = []
    if alarm and not tested:
        allowed.append("RESET")
    if not verified:
        allowed.append("SCAN")
    elif attempts == 0 or not alarm:
        if zone not in ("free", "rail", "corner"):
            raise ValueError("unknown zone")
        if zone == "free":
            allowed.append("GRASP")
        if zone != "corner":
            allowed.append("TURN")
        if not pushed and not alarm and zone != "free":
            allowed.append("PUSH")
    if "RESET" in allowed and not attempts and history.count("PULSE") < 2 and not pushed:
        allowed.append("PULSE")
    if allowed and history and history[-1] == "PULSE":
        allowed.append("RECHECK")
    return (*allowed, "ASK")


def _scores(logits, legal):
    if len(logits) != len(TOOLS) or not all(map(isfinite, logits)):
        raise ValueError("expected eight finite scores")
    if not legal or len(set(legal)) != len(legal) or not set(legal) <= set(TOOLS):
        raise ValueError("invalid tool mask")
    return {tool: x for tool, x in zip(TOOLS, logits) if tool in legal}


def pick(logits, legal):
    """Match online tie breaking in A–H order, even if the mask is reordered."""
    scores = _scores(logits, legal)
    return max(scores, key=scores.get)


def _log_probs(logits, legal):
    scores = _scores(logits, legal)
    top = max(scores.values())
    z = log(fsum(exp(x - top) for x in scores.values()))
    return {tool: x - top - z for tool, x in scores.items()}


def sft_loss(logits, legal, target):
    """Per-example cross-entropy on the issued teacher action."""
    if target not in legal:
        raise ValueError("teacher action outside legal set")
    return (-0.7 * _log_probs(logits, legal)[target]
            -0.3 * _log_probs(logits, TOOLS)[target])


def utility(*, success, unsafe, late, empty_order, used_fraction):
    """Terminal flags are counted once per order, never passed to the actor."""
    if not isfinite(used_fraction) or used_fraction < 0:
        raise ValueError("invalid fraction of budget used")
    return (float(success) - 2 * int(unsafe) - 0.25 * int(late)
            - 0.1 * int(empty_order) - 0.02 * min(used_fraction, 2.0))


class Step(NamedTuple):
    loss: float
    gradient: tuple
    sampled_action: str | None
    sampled_reward: float | None


def bandit_loss(logits, reference, rewards, *, method="exact", baseline=0.0, draw=choices):
    """One context. Average gradients across the batch before the optimizer step.

    Both methods minimize 0.06 KL(policy || frozen SFT) minus their own
    return objective. The sampled surrogate and exact loss have different
    scalar values. Their policy gradients agree in expectation.
    """
    log_p = _log_probs(logits, FIRST)
    log_ref = _log_probs(reference, FIRST)
    p = {a: exp(log_p[a]) for a in FIRST}
    ratio = {a: log_p[a] - log_ref[a] for a in FIRST}
    kl = fsum(p[a] * ratio[a] for a in FIRST)
    grad = {a: 0.06 * p[a] * (ratio[a] - kl) for a in FIRST}
    action = observed = None
    if method == "exact":
        target = fsum(p[a] * rewards[a] for a in FIRST)
        for a in FIRST:
            grad[a] -= p[a] * (rewards[a] - target)
    elif method == "sampled":
        # REINFORCE queries only this branch. The baseline uses previous batches.
        action, = draw(FIRST, weights=[p[a] for a in FIRST], k=1)
        observed = rewards[action]
        advantage = observed - baseline
        target = advantage * log_p[action]
        for a in FIRST:
            grad[a] -= advantage * (int(a == action) - p[a])
    else:
        raise ValueError("unknown training objective")
    if not isfinite(target):
        raise ValueError("non-finite target")
    return Step(0.06 * kl - target, tuple(grad.get(a, 0.0) for a in TOOLS), action, observed)


def update_baseline(previous, sampled_rewards):
    """Call once per sampled minibatch, after computing all its advantages."""
    return 0.9 * previous + 0.1 * fsum(sampled_rewards) / len(sampled_rewards)


if __name__ == "__main__":
    from random import Random

    q = (0.5, 0.5, 0.2, 0.1, -0.2, 1.0, 0.0, -0.4)
    returns = {"RESET": 0.9, "SCAN": 0.4, "PULSE": -0.1, "ASK": -0.01}
    print("Synthetic example | raw", pick(q, TOOLS), "| legal", pick(q, FIRST))
    print("Teacher RESET | SFT loss", round(sft_loss(q, FIRST, "RESET"), 4))
    for mode in ("exact", "sampled"):
        step = bandit_loss(q, (0.0,) * 8, returns, method=mode, draw=Random(1).choices)
        print(mode, "| draw", step.sampled_action, "| dL/dlogits", tuple(round(x, 4) for x in step.gradient))
