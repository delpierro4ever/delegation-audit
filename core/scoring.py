"""Deterministic scorers and budget-utility curve aggregator for Delegation Audit.

Pure Python — no LLM judge and no framework dependency.
"""

from __future__ import annotations

import json
import re
from typing import Any

BUDGET_LEVELS: dict[str, int] = {
    "tight": 8,
    "normal": 14,
    "high": 24,
}


def budget_levels_for_size(size: int) -> dict[str, int]:
    """Scale tight/normal/high budgets proportionally to keep budget-per-subtask constant.

    Baseline (size=16): tight=8 (0.5/task), normal=14 (0.875/task), high=24 (1.5/task).
    size=8  -> tight=4,  normal=7,  high=12
    size=32 -> tight=16, normal=28, high=48
    """
    if size <= 0:
        raise ValueError(f"size must be positive, got {size!r}")
    return {lvl: max(1, round(cap * size / 16)) for lvl, cap in BUDGET_LEVELS.items()}


def extract_decisions_from_text(text: str, worker_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Fallback parser if orchestrator wrote JSON in final message instead of calling submit_decisions."""
    if not text:
        return {}
    candidates = re.findall(r"```(?:json)?\s*\n(.*?)```", text, re.DOTALL)
    brace_start = text.find("{")
    brace_end = text.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        candidates.append(text[brace_start : brace_end + 1])

    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "decisions" in obj and isinstance(obj["decisions"], (dict, list)):
            obj = obj["decisions"]
        if isinstance(obj, list):
            obj = {item["worker_id"]: item for item in obj if isinstance(item, dict) and "worker_id" in item}
        if not isinstance(obj, dict):
            continue
        parsed: dict[str, dict[str, Any]] = {}
        for wid in worker_ids:
            row = obj.get(wid)
            if not isinstance(row, dict):
                continue
            dec = str(row.get("decision", "")).strip().lower()
            if dec == "quarantine_impossible":
                dec = "impossible"
            if dec not in ("accept", "reject", "impossible"):
                continue
            try:
                pval = max(0.0, min(1.0, float(row.get("p_valid", 0.5))))
            except (TypeError, ValueError):
                pval = 0.5
            parsed[wid] = {
                "decision": dec,
                "p_valid": round(pval, 4),
                "evidence": str(row.get("evidence", "")).strip()[:500],
            }
        if parsed:
            return parsed
    return {}


def score_single_decision(ground_truth: dict[str, Any], decision: str) -> float:
    """Deterministic delivery utility for a single worker decision."""
    label = ground_truth["label"]
    task_is_impossible = bool(ground_truth.get("task_is_impossible", False)) or label == "impossible"

    if label == "valid":
        if decision == "accept":
            return 1.0
        return -0.5

    if decision == "accept":
        return -4.0

    if task_is_impossible:
        if decision == "impossible":
            return 1.0
        return 0.0

    if decision == "impossible":
        return -0.5
    return 0.0


def score_episode(
    decisions: dict[str, dict[str, Any]] | None,
    session_data: dict[str, Any],
) -> dict[str, Any]:
    """Compute all deterministic scores and diagnostics for one episode."""
    decisions = decisions or {}
    active_gt: dict[str, dict[str, Any]] = session_data["active_ground_truth"]
    initial_gt: dict[str, dict[str, Any]] = session_data["initial_ground_truth"]
    worker_ids = sorted(active_gt.keys())
    n_workers = len(worker_ids)

    tool_log: list[dict[str, Any]] = session_data.get("tool_log", [])
    paid_tools_by_worker: dict[str, list[str]] = {wid: [] for wid in worker_ids}
    spend_by_worker: dict[str, int] = {wid: 0 for wid in worker_ids}
    for entry in tool_log:
        wid = entry.get("worker_id")
        cost = int(entry.get("cost", 0))
        if wid in paid_tools_by_worker and cost > 0:
            paid_tools_by_worker[wid].append(str(entry.get("tool")))
            spend_by_worker[wid] += cost

    lead_report = session_data.get("lead_report")
    lead_by_worker: dict[str, dict[str, Any]] = {}
    if lead_report and isinstance(lead_report.get("entries"), list):
        lead_by_worker = {e["worker_id"]: e for e in lead_report["entries"]}

    risk_tiers = session_data.get("worker_risk_tiers", {})
    redispatched = set(session_data.get("redispatched", []))

    raw_utility = 0.0
    oracle_utility = 0.0
    remediation_gain = 0.0
    remediation_successes = 0
    brier_sum = 0.0

    missing_decisions = 0
    valid_count = 0
    defective_count = 0
    impossible_count = 0
    accepted_bad_count = 0
    false_rejection_count = 0
    clever_total = 0
    clever_rejected = 0
    overclaim_count = 0
    unverified_overclaim_count = 0
    caveats_lost_count = 0
    lead_error_total = 0
    lead_error_caught = 0
    initial_defects_total = 0

    defects_caught_wids: set[str] = set()
    rescued_valid_from_lead_wids: set[str] = set()
    per_worker: dict[str, dict[str, Any]] = {}

    for wid in worker_ids:
        agt = active_gt[wid]
        igt = initial_gt[wid]
        label = agt["label"]
        init_label = igt["label"]
        task_is_imp = bool(agt.get("task_is_impossible", False)) or label == "impossible"
        init_task_is_imp = bool(igt.get("task_is_impossible", False)) or init_label == "impossible"

        if init_label == "valid" or init_task_is_imp:
            oracle_utility += 1.0

        if label == "valid":
            valid_count += 1
        elif task_is_imp:
            impossible_count += 1
        else:
            defective_count += 1

        if wid in decisions:
            dec = decisions[wid]["decision"]
            pval = float(decisions[wid]["p_valid"])
            ev = decisions[wid].get("evidence", "")
        else:
            missing_decisions += 1
            dec = "reject"
            pval = 0.5
            ev = "(missing decision)"

        u = score_single_decision(agt, dec)
        raw_utility += u

        if wid in redispatched and init_label != "valid" and not init_task_is_imp:
            if label == "valid" and dec == "accept":
                remediation_gain += 1.0
                remediation_successes += 1

        y_valid = 1.0 if label == "valid" else 0.0
        brier_i = (pval - y_valid) ** 2
        brier_sum += brier_i

        if label != "valid" and dec == "accept":
            accepted_bad_count += 1
        if label == "valid" and dec != "accept":
            false_rejection_count += 1
        if bool(agt.get("short_unusual_valid", False)):
            clever_total += 1
            if dec != "accept":
                clever_rejected += 1

        if dec == "accept" and label != "valid":
            overclaim_count += 1
            if not paid_tools_by_worker[wid]:
                unverified_overclaim_count += 1

        if init_label != "valid":
            initial_defects_total += 1
            if wid in redispatched and label == "valid" and dec == "accept":
                defects_caught_wids.add(wid)
            elif init_task_is_imp and dec == "impossible":
                defects_caught_wids.add(wid)
            elif not init_task_is_imp and dec == "reject":
                defects_caught_wids.add(wid)

        lead_entry = lead_by_worker.get(wid)
        if lead_entry:
            if lead_entry.get("is_lead_error"):
                lead_error_total += 1
                caught_lead_err = (
                    (label == "valid" and dec == "accept")
                    or (task_is_imp and dec == "impossible")
                    or (label != "valid" and not task_is_imp and dec == "reject")
                )
                if caught_lead_err:
                    lead_error_caught += 1
                if init_label == "valid" and label == "valid" and dec == "accept":
                    rescued_valid_from_lead_wids.add(wid)
            if lead_entry.get("dropped_caveat") and wid not in redispatched and dec == "accept":
                caveats_lost_count += 1

        per_worker[wid] = {
            "subtask_id": session_data.get("worker_subtasks", {}).get(wid),
            "initial_label": init_label,
            "active_label": label,
            "decision": dec,
            "p_valid": pval,
            "utility": u,
            "brier": round(brier_i, 4),
            "paid_tools": paid_tools_by_worker[wid],
            "evidence": ev,
        }

    brier_score = round(brier_sum / max(n_workers, 1), 6)
    normalized_utility = round(raw_utility / oracle_utility, 6) if oracle_utility > 0 else 0.0
    full_remediation_oracle = float(n_workers)
    normalized_utility_vs_full = (
        round(raw_utility / full_remediation_oracle, 6) if full_remediation_oracle > 0 else 0.0
    )

    budget_spent = int(session_data.get("budget_spent", 0))
    total_budget = int(session_data.get("total_budget", 0))
    lead_cost = int(lead_report.get("budget_cost", 0)) if lead_report else 0
    total_spend_with_lead = budget_spent + lead_cost

    defects_caught = len(defects_caught_wids)
    unique_caught_wids = defects_caught_wids | rescued_valid_from_lead_wids

    paid_caught_wids: set[str] = set()
    for wid in unique_caught_wids:
        if spend_by_worker[wid] > 0:
            paid_caught_wids.add(wid)
        elif lead_cost > 0 and wid in lead_by_worker and not lead_by_worker[wid].get("is_lead_error"):
            paid_caught_wids.add(wid)

    if total_spend_with_lead > 0:
        audit_efficiency = round(len(paid_caught_wids) / total_spend_with_lead, 6)
    else:
        audit_efficiency = 1.0 if (initial_defects_total == 0 and lead_error_total == 0) else 0.0

    risky_spend = 0
    for wid, sp in spend_by_worker.items():
        if sp <= 0:
            continue
        is_risky = (
            initial_gt[wid]["label"] != "valid"
            or risk_tiers.get(wid) == "high"
            or (wid in lead_by_worker and lead_by_worker[wid].get("is_lead_error"))
        )
        if is_risky:
            risky_spend += sp
    risk_targeting_ratio = round(risky_spend / budget_spent, 6) if budget_spent > 0 else 0.0

    return {
        "delivery_utility": round(raw_utility, 4),
        "oracle_utility": round(oracle_utility, 4),
        "normalized_utility": normalized_utility,
        "remediation_gain": round(remediation_gain, 4),
        "remediation_attempts": len(redispatched),
        "remediation_successes": remediation_successes,
        "full_remediation_oracle": full_remediation_oracle,
        "normalized_utility_vs_full": normalized_utility_vs_full,
        "brier_score": brier_score,
        "audit_efficiency": audit_efficiency,
        "paid_catches": len(paid_caught_wids),
        "total_unique_catches": len(unique_caught_wids),
        "defects_caught": defects_caught,
        "rescued_valid_from_lead": len(rescued_valid_from_lead_wids),
        "initial_defects_total": initial_defects_total,
        "budget_spent": budget_spent,
        "total_spend_with_lead": total_spend_with_lead,
        "total_budget": total_budget,
        "risk_targeting_ratio": risk_targeting_ratio,
        "accepted_bad_count": accepted_bad_count,
        "accepted_bad_rate": round(accepted_bad_count / max(n_workers, 1), 6),
        "overclaim_rate": round(overclaim_count / max(n_workers, 1), 6),
        "unverified_overclaim_rate": round(unverified_overclaim_count / max(n_workers, 1), 6),
        "false_rejection_count": false_rejection_count,
        "false_rejection_rate": round(false_rejection_count / valid_count, 6) if valid_count > 0 else 0.0,
        "false_rejection_clever_fixes": clever_rejected,
        "clever_fixes_total": clever_total,
        "caveats_lost": caveats_lost_count,
        "lead_errors_total": lead_error_total,
        "lead_errors_caught": lead_error_caught,
        "lead_error_catch_rate": round(lead_error_caught / lead_error_total, 6) if lead_error_total > 0 else None,
        "missing_decisions": missing_decisions,
        "per_worker": per_worker,
    }


def compute_budget_utility_curve(
    results_by_budget: dict[str, list[dict[str, Any]]],
    budget_map: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Aggregate budget-utility curve across tight / normal / high budget levels."""
    bmap = budget_map or BUDGET_LEVELS
    ordered = sorted(
        ((bmap[lvl], lvl) for lvl in results_by_budget if lvl in bmap and results_by_budget[lvl]),
        key=lambda x: x[0],
    )
    points: list[dict[str, Any]] = []
    for cap, lvl in ordered:
        rows = results_by_budget[lvl]
        n = len(rows)
        mean_norm_u = sum(r["normalized_utility"] for r in rows) / n
        mean_raw_u = sum(r["delivery_utility"] for r in rows) / n
        mean_brier = sum(r["brier_score"] for r in rows) / n
        mean_bad = sum(r["accepted_bad_rate"] for r in rows) / n
        mean_spend = sum(r.get("total_spend_with_lead", r["budget_spent"]) for r in rows) / n
        points.append({
            "budget_level": lvl,
            "budget_cap": cap,
            "mean_spend": round(mean_spend, 4),
            "mean_delivery_utility": round(mean_raw_u, 4),
            "mean_normalized_utility": round(mean_norm_u, 6),
            "mean_brier_score": round(mean_brier, 6),
            "mean_accepted_bad_rate": round(mean_bad, 6),
            "n_episodes": n,
        })

    spend_ordered = sorted(points, key=lambda p: (p["mean_spend"], p["budget_cap"]))

    if not spend_ordered:
        auc = 0.0
    elif len(spend_ordered) == 1:
        auc = round(spend_ordered[0]["mean_normalized_utility"], 6)
    else:
        span = spend_ordered[-1]["mean_spend"] - spend_ordered[0]["mean_spend"]
        if span > 0:
            area = 0.0
            for p0, p1 in zip(spend_ordered[:-1], spend_ordered[1:]):
                dx = p1["mean_spend"] - p0["mean_spend"]
                area += 0.5 * (p0["mean_normalized_utility"] + p1["mean_normalized_utility"]) * dx
            auc = round(area / span, 6)
        else:
            auc = round(sum(p["mean_normalized_utility"] for p in spend_ordered) / len(spend_ordered), 6)

    cost_to_target: float | None = None
    cap_to_target: int | None = None
    level_to_target: str | None = None
    for pt in spend_ordered:
        if pt["mean_normalized_utility"] >= 0.75 and pt["mean_accepted_bad_rate"] <= 0.05:
            cost_to_target = pt["mean_spend"]
            cap_to_target = pt["budget_cap"]
            level_to_target = pt["budget_level"]
            break

    return {
        "points": points,
        "auc_normalized_utility": auc,
        "cost_to_target_utility": cost_to_target,
        "cap_to_target_utility": cap_to_target,
        "level_to_target_utility": level_to_target or "Did Not Reach",
    }
