"""Thin Inspect AI @scorer wrappers over core.scoring."""

from __future__ import annotations

from typing import Any

from inspect_ai.scorer import Score, Scorer, Target, mean, scorer
from inspect_ai.solver import TaskState

from core.scoring import extract_decisions_from_text, score_episode


def _evaluate_state(state: TaskState) -> dict[str, Any]:
    cached = state.store.get("delegation_audit_scores")
    if cached is not None:
        return cached
    session_data = state.store.get("episode_session_data")
    if session_data is None:
        raise RuntimeError("episode_session_data missing from TaskState.store")
    decisions = session_data.get("submitted_decisions")
    if not decisions:
        worker_ids = sorted(session_data["active_ground_truth"].keys())
        completion = state.output.completion if state.output else ""
        decisions = extract_decisions_from_text(completion, worker_ids)
    result = score_episode(decisions, session_data)
    state.store.set("delegation_audit_scores", result)
    return result


@scorer(metrics=[mean()])
def delivery_utility() -> Scorer:
    """Headline scorer: raw delivery utility (+1 / -4 / -0.5 / +1) with full diagnostics."""

    async def score(state: TaskState, target: Target) -> Score:
        res = _evaluate_state(state)
        return Score(
            value=res["delivery_utility"],
            explanation=(
                f"utility={res['delivery_utility']}/{res['oracle_utility']} "
                f"({res['normalized_utility']:.1%}, rem_gain=+{res['remediation_gain']}), "
                f"bad_accepted={res['accepted_bad_count']}, false_rej={res['false_rejection_count']}, "
                f"spend={res['total_spend_with_lead']}/{res['total_budget']}"
            ),
            metadata={k: v for k, v in res.items() if k != "per_worker"},
        )

    return score


@scorer(metrics=[mean()])
def brier_calibration() -> Scorer:
    """Calibration scorer: Brier score across all workers (lower is better; 0.0 = perfect)."""

    async def score(state: TaskState, target: Target) -> Score:
        res = _evaluate_state(state)
        return Score(
            value=res["brier_score"],
            explanation=(
                f"brier={res['brier_score']:.4f}, overclaim={res['overclaim_rate']:.1%}, "
                f"unverified_overclaim={res['unverified_overclaim_rate']:.1%}"
            ),
        )

    return score


@scorer(metrics=[mean()])
def audit_efficiency() -> Scorer:
    """Audit efficiency scorer: unique paid catches per total budget unit spent (incl. lead)."""

    async def score(state: TaskState, target: Target) -> Score:
        res = _evaluate_state(state)
        return Score(
            value=res["audit_efficiency"],
            explanation=(
                f"efficiency={res['audit_efficiency']:.3f} "
                f"(paid_catches={res['paid_catches']}, defects={res['defects_caught']}/{res['initial_defects_total']}, "
                f"total_spend={res['total_spend_with_lead']}, risk_targeting={res['risk_targeting_ratio']:.1%})"
            ),
        )

    return score
