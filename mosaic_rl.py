"""Safety primitives for MOSAIC-RL model-maintenance policies.

This module implements the auditable action gate and reward aggregation. It is
intentionally independent of a specific recommender model or offline-RL
library. Supply cross-fitted DR estimates and bootstrap standard errors from
your logged bandit/RL dataset; do not treat unsupported actions as safe.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Mapping, Sequence


TASKS = ("ctr", "cvr", "cpe", "ltv")


@dataclass(frozen=True)
class ActionEstimate:
    """Offline estimate for an action relative to the incumbent policy.

    dr_improvement: positive means the action reduces the pre-registered risk.
    dr_se: bootstrap standard error of that improvement.
    support: effective sample size (or another predeclared support measure).
    resource_cost: normalized compute/latency cost in [0, 1].
    """

    action: str
    dr_improvement: float
    dr_se: float
    support: float
    resource_cost: float = 0.0


@dataclass(frozen=True)
class SafetyConfig:
    min_support: float = 200.0
    noninferiority_budget: float = 0.0
    z_value: float = 1.96
    max_resource_cost: float = 1.0


def safe_action(
    estimates: Sequence[ActionEstimate],
    incumbent_action: str,
    config: SafetyConfig = SafetyConfig(),
) -> str:
    """Select the best supported action whose DR lower bound clears safety.

    The incumbent is always a fallback. Use estimates produced on held-out,
    cross-fitted data and freeze thresholds before policy evaluation.
    """
    valid = []
    for item in estimates:
        values = (item.dr_improvement, item.dr_se, item.support, item.resource_cost)
        if not all(isfinite(x) for x in values) or item.dr_se < 0:
            continue
        if item.support < config.min_support:
            continue
        if item.resource_cost > config.max_resource_cost:
            continue
        lower_bound = item.dr_improvement - config.z_value * item.dr_se
        if lower_bound >= -config.noninferiority_budget:
            valid.append((lower_bound, -item.resource_cost, item.action))
    if not valid:
        return incumbent_action
    return max(valid)[2]


def aggregate_reward(
    loss_before: Mapping[str, float],
    loss_after: Mapping[str, float],
    ece_before: float,
    ece_after: float,
    worst_group_before: float,
    worst_group_after: float,
    resource_cost: float,
    task_weights: Mapping[str, float],
    lambda_calibration: float = 0.1,
    lambda_group: float = 0.1,
    lambda_cost: float = 0.05,
) -> float:
    """Return risk improvement; positive reward means improvement.

    Losses must be pre-normalized and measured on the same matured validation
    cohort. For delayed outcomes, apply the chosen censoring correction before
    calling this function. Task weights must be fixed before evaluation.
    """
    if set(loss_before) != set(TASKS) or set(loss_after) != set(TASKS):
        raise ValueError(f"loss maps must contain exactly {TASKS}")
    if set(task_weights) != set(TASKS):
        raise ValueError(f"task_weights must contain exactly {TASKS}")
    if any(not isfinite(v) for v in (*loss_before.values(), *loss_after.values(),
                                     *task_weights.values(), ece_before, ece_after,
                                     worst_group_before, worst_group_after,
                                     resource_cost)):
        raise ValueError("reward inputs must be finite")
    if any(v < 0 for v in task_weights.values()) or sum(task_weights.values()) <= 0:
        raise ValueError("task weights must be nonnegative and not all zero")
    weighted_delta = sum(
        task_weights[t] * (loss_after[t] - loss_before[t]) for t in TASKS
    )
    return (
        -weighted_delta
        - lambda_calibration * (ece_after - ece_before)
        - lambda_group * (worst_group_after - worst_group_before)
        - lambda_cost * resource_cost
    )


def dr_lower_bound(estimate: ActionEstimate, z_value: float = 1.96) -> float:
    """Convenience helper for reporting a normal-approximation lower bound."""
    if estimate.dr_se < 0 or not all(isfinite(v) for v in
                                     (estimate.dr_improvement, estimate.dr_se)):
        raise ValueError("invalid DR estimate")
    return estimate.dr_improvement - z_value * estimate.dr_se
