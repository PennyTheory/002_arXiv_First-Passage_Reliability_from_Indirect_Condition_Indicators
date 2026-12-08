from __future__ import annotations

from dataclasses import dataclass
from math import comb, ceil
from typing import Iterable


@dataclass(frozen=True)
class IssueContext:
    physical_unit: str
    role: str
    threshold_semantics: str
    candidate_drifts: tuple[float, ...]
    candidate_curvatures: tuple[float, ...]
    horizon: int


@dataclass(frozen=True)
class HiddenTruth:
    true_branch: str
    shock_count: int
    failed: bool


def bridge(z: float, curvature: float) -> float:
    return z + curvature * z * z


def inverse_bridge(y: float, curvature: float) -> float:
    if curvature == 0.0:
        return y
    return (-1.0 + (1.0 + 4.0 * curvature * y) ** 0.5) / (2.0 * curvature)


def binomial_tail(n: int, p: float, minimum: int) -> float:
    if minimum <= 0:
        return 1.0
    if minimum > n:
        return 0.0
    return sum(
        comb(n, k) * p ** k * (1.0 - p) ** (n - k)
        for k in range(minimum, n + 1)
    )


def failure_probability(
    *, initial_state: float, drift: float, horizon: int, threshold: float,
    shock_probability: float, shock_size: float, action_multiplier: float,
) -> float:
    deterministic = initial_state + drift * action_multiplier * horizon
    if deterministic >= threshold:
        return 1.0
    if shock_size == 0.0:
        return 0.0
    needed = ceil((threshold - deterministic) / shock_size)
    return min(1.0, max(0.0, binomial_tail(horizon, shock_probability, needed)))


def candidate_bounds(
    *, drifts: Iterable[float], curvatures: Iterable[float], semantics: str,
    initial_state: float, horizon: int, threshold: float,
    shock_probability: float, shock_size: float, action_multiplier: float,
) -> tuple[float, float, tuple[float, ...]]:
    values = []
    for drift in drifts:
        for curvature in curvatures:
            if semantics in {"LATENT_EQUIVARIANT", "OBSERVED_OPERATIONAL"}:
                base_threshold = threshold
            elif semantics == "PHYSICAL_PROXY":
                base_threshold = bridge(threshold, curvature)
            else:
                raise ValueError(f"invalid threshold semantics: {semantics}")
            values.append(failure_probability(
                initial_state=initial_state, drift=drift, horizon=horizon,
                threshold=base_threshold, shock_probability=shock_probability,
                shock_size=shock_size, action_multiplier=action_multiplier,
            ))
    if not values:
        raise ValueError("candidate class must be nonempty")
    return min(values), max(values), tuple(values)


def choose_action(
    *, context: IssueContext, initial_state: float, threshold: float,
    shock_probability: float, shock_size: float, alpha: float,
    derate_multiplier: float, costs: dict[str, float], failure_cost: float,
) -> dict[str, object]:
    if context.threshold_semantics not in {
            "LATENT_EQUIVARIANT", "OBSERVED_OPERATIONAL", "PHYSICAL_PROXY"}:
        return {
            "action": "REFUSE", "fallback": "STOP", "safe_actions": ["STOP"],
            "reason": "invalid threshold semantics", "risk_upper": None,
        }
    multipliers = {"CONTINUE": 1.0, "DERATE": derate_multiplier}
    risks = {}
    means = {}
    for action, multiplier in multipliers.items():
        _, upper, values = candidate_bounds(
            drifts=context.candidate_drifts,
            curvatures=context.candidate_curvatures,
            semantics=context.threshold_semantics,
            initial_state=initial_state, horizon=context.horizon,
            threshold=threshold, shock_probability=shock_probability,
            shock_size=shock_size, action_multiplier=multiplier,
        )
        risks[action] = upper
        means[action] = sum(values) / len(values)
    safe = [action for action in ("CONTINUE", "DERATE") if risks[action] <= alpha]
    safe.append("STOP")
    expected = {
        "CONTINUE": costs["CONTINUE"] + failure_cost * means["CONTINUE"],
        "DERATE": costs["DERATE"] + failure_cost * means["DERATE"],
        "STOP": costs["STOP"],
    }
    action = min(safe, key=lambda name: (expected[name], name))
    return {
        "action": action, "fallback": None, "safe_actions": safe,
        "reason": "minimum expected loss within structurally safe actions",
        "risk_upper": risks.get(action, 0.0), "risk_by_action": risks,
        "expected_loss_by_action": expected,
    }


def frechet_outer(
    soft_interval: tuple[float, float], hard_interval: tuple[float, float],
) -> tuple[float, float]:
    ls, us = soft_interval
    lh, uh = hard_interval
    if not (0.0 <= ls <= us <= 1.0 and 0.0 <= lh <= uh <= 1.0):
        raise ValueError("survival intervals must be ordered subsets of [0,1]")
    return max(0.0, ls + lh - 1.0), min(us, uh)

