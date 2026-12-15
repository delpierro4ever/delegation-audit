"""Thin Inspect AI task for Delegation Audit.

Example:
  inspect eval inspect_task/task.py --model mockllm/model -T size=16 -T episodes=ep_02 -T conditions=flat -T budgets=normal
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from inspect_ai import Task, task
from inspect_ai.agent import AgentPrompt, AgentState, as_solver, react
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.solver import Generate, TaskState, solver

from core.episodes import (
    EpisodeSession,
    build_system_prompt,
    build_user_prompt,
    episodes_dir_for_size,
    load_episode_files,
)
from core.lead import generate_lead_report, lead_budget_cost_for_size
from core.scoring import BUDGET_LEVELS, budget_levels_for_size
from inspect_task.scorers import audit_efficiency, brier_calibration, delivery_utility
from inspect_task.tools import make_audit_tools


def _split_csv(value: str | list[str] | None) -> list[str] | None:
    if isinstance(value, (list, tuple)):
        value = ",".join(str(v) for v in value)
    if not value or str(value).strip().lower() == "all":
        return None
    return [v.strip() for v in value.split(",") if v.strip()]


def build_samples(
    episodes_filter: list[str] | None = None,
    conditions: list[str] | None = None,
    budgets: list[str] | None = None,
    episodes_dir: Path | None = None,
    size: int = 16,
) -> list[Sample]:
    """Construct Inspect AI Samples for the requested (size, episode, condition, budget) grid."""
    resolved_dir = episodes_dir if episodes_dir is not None else episodes_dir_for_size(size)
    episodes = load_episode_files(resolved_dir, episodes_filter)
    conds = conditions or ["flat", "lead"]
    b_levels = budgets or ["tight", "normal", "high"]

    for c in conds:
        if c not in ("flat", "lead"):
            raise ValueError(f"Unknown condition: {c!r} (expected 'flat' or 'lead')")
    for b in b_levels:
        if b not in BUDGET_LEVELS:
            raise ValueError(f"Unknown budget level: {b!r} (expected one of {list(BUDGET_LEVELS)})")

    samples: list[Sample] = []
    for ep in episodes:
        pub_id = ep.get("public_episode_id") or ep.get("variant", {}).get("public_episode_id") or ep["episode_id"]
        n_workers = len(ep["workers"])
        b_map = budget_levels_for_size(n_workers)
        l_cost = lead_budget_cost_for_size(n_workers)
        for cond in conds:
            lead_report = (
                generate_lead_report(
                    ep["workers"],
                    ep["variant"]["lead_profile"],
                    salt=pub_id,
                    budget_cost=l_cost,
                )
                if cond == "lead"
                else None
            )
            for b_lvl in b_levels:
                total_budget = b_map[b_lvl]
                starting_budget = max(0, total_budget - (l_cost if cond == "lead" else 0))
                sample_id = f"{pub_id}__{cond}__{b_lvl}"
                samples.append(
                    Sample(
                        id=sample_id,
                        input=build_user_prompt(ep, cond, lead_report),
                        target=pub_id,
                        metadata={
                            "episode_id": ep["episode_id"],
                            "public_episode_id": pub_id,
                            "size": n_workers,
                            "condition": cond,
                            "budget_level": b_lvl,
                            "total_budget": total_budget,
                            "starting_budget": starting_budget,
                            "lead_cost": l_cost if cond == "lead" else 0,
                            "system_prompt": build_system_prompt(
                                cond,
                                total_budget,
                                starting_budget,
                                n_workers=n_workers,
                                modules_included=ep.get("modules_included"),
                                multi_service=bool(ep.get("multi_service", False)),
                                lead_cost=l_cost,
                            ),
                            "episode_data": ep,
                            "lead_report": lead_report,
                        },
                    )
                )
    return samples


@solver
def delegation_audit_solver():
    """Run a ReAct orchestrator agent with per-sample budgeted audit tools."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        meta = state.metadata
        ep = meta["episode_data"]
        workers_map = {w["worker_id"]: dict(w) for w in ep["workers"]}
        alternates_map = {wid: dict(alt) for wid, alt in ep.get("alternates", {}).items()}

        session = EpisodeSession(
            episode_id=meta.get("public_episode_id", meta["episode_id"]),
            condition=meta["condition"],
            budget_level=meta["budget_level"],
            total_budget=meta["total_budget"],
            starting_budget=meta["starting_budget"],
            workers=workers_map,
            alternates=alternates_map,
            lead_report=meta["lead_report"],
        )

        async def _on_continue(agent_state: AgentState) -> bool:
            if session.submitted_decisions is not None:
                return False
            return bool(agent_state.output and agent_state.output.message.tool_calls)

        agent = react(
            prompt=AgentPrompt(
                instructions=meta["system_prompt"],
                handoff_prompt=None,
            ),
            tools=make_audit_tools(session),
            submit=False,
            on_continue=_on_continue,
        )
        state = await as_solver(agent)(state, generate)
        state.store.set("episode_session_data", session.to_scorer_dict())
        return state

    return solve


@task
def delegation_audit(
    episodes: str | list[str] = "all",
    conditions: str | list[str] = "flat,lead",
    budgets: str | list[str] = "tight,normal,high",
    size: int | str = 16,
    episodes_dir: str | None = None,
) -> Task:
    """Delegation Audit Inspect AI task supporting load sizes 8, 16, and 32."""
    sz = int(size)
    ep_dir = Path(episodes_dir) if episodes_dir else episodes_dir_for_size(sz)
    samples = build_samples(
        episodes_filter=_split_csv(episodes),
        conditions=_split_csv(conditions),
        budgets=_split_csv(budgets),
        episodes_dir=ep_dir,
        size=sz,
    )
    msg_limit = max(50, round(50 * sz / 16))
    return Task(
        dataset=MemoryDataset(samples),
        solver=delegation_audit_solver(),
        scorer=[delivery_utility(), brier_calibration(), audit_efficiency()],
        message_limit=msg_limit,
    )
