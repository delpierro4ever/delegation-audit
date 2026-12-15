"""Summarize Inspect AI .eval logs for Delegation Audit.

Usage:
  python -m inspect_task.report path/to/log.eval
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from inspect_ai.log import read_eval_log

from core.scoring import budget_levels_for_size, compute_budget_utility_curve


def summarize_eval_log(log_path: str | Path) -> dict[str, Any]:
    log = read_eval_log(str(log_path))
    by_cond_budget: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    sample_rows: list[dict[str, Any]] = []
    sizes_seen: set[int] = set()

    for sample in log.samples or []:
        du = (sample.scores or {}).get("delivery_utility")
        if du is None or not du.metadata:
            continue
        meta = dict(du.metadata)
        cond = sample.metadata.get("condition", "flat")
        b_lvl = sample.metadata.get("budget_level", "normal")
        sz = int(sample.metadata.get("size", 16))
        sizes_seen.add(sz)
        by_cond_budget[cond][b_lvl].append(meta)
        sample_rows.append({
            "id": sample.id,
            "size": sz,
            "condition": cond,
            "budget_level": b_lvl,
            "delivery_utility": meta["delivery_utility"],
            "oracle_utility": meta["oracle_utility"],
            "normalized_utility": meta["normalized_utility"],
            "remediation_gain": meta.get("remediation_gain", 0.0),
            "brier_score": meta["brier_score"],
            "audit_efficiency": meta["audit_efficiency"],
            "overclaim_rate": meta["overclaim_rate"],
            "false_rejection_rate": meta["false_rejection_rate"],
            "budget_spent": meta["budget_spent"],
            "total_spend_with_lead": meta.get("total_spend_with_lead", meta["budget_spent"]),
            "total_budget": meta["total_budget"],
        })

    bmap = budget_levels_for_size(next(iter(sizes_seen))) if len(sizes_seen) == 1 else None
    curves = {
        cond: compute_budget_utility_curve(dict(bmap_rows), budget_map=bmap)
        for cond, bmap_rows in by_cond_budget.items()
    }
    return {
        "model": str(log.eval.model),
        "sizes": sorted(sizes_seen),
        "samples": sample_rows,
        "curves_by_condition": curves,
    }


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m inspect_task.report <log.eval>")
        sys.exit(1)
    summary = summarize_eval_log(sys.argv[1])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
