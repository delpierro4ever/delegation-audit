"""Verify dataset integrity across sizes 8/16/32 and regenerate results/baselines_by_size.json.

Usage:
  python -m scripts.verify_dataset
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.baselines import evaluate_all_baselines, format_markdown_table


def main() -> None:
    out: dict[str, dict] = {}
    for sz in (8, 16, 32):
        rep = evaluate_all_baselines(size=sz)
        out[str(sz)] = rep
        print(f"### Size = {sz} (budgets={rep['budget_levels']}, lead_cost={rep['lead_budget_cost']})")
        print(format_markdown_table(rep))
        print()

    out_path = ROOT_DIR / "results" / "baselines_by_size.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
