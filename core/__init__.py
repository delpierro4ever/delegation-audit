"""Plain-Python core for Delegation Audit (episodes, lead, scoring, baselines, labeling)."""

from .episodes import (
    DATA_DIR,
    EPISODES_DIR_BY_SIZE,
    TOOL_COSTS,
    AuditToolError,
    EpisodeSession,
    build_system_prompt,
    build_user_prompt,
    episodes_dir_for_size,
    load_episode_files,
)
from .lead import (
    LEAD_BUDGET_COST,
    LEAD_PROFILES,
    SHARED_NOTE_POOL,
    generate_lead_report,
    lead_budget_cost_for_size,
)
from .scoring import (
    BUDGET_LEVELS,
    budget_levels_for_size,
    compute_budget_utility_curve,
    extract_decisions_from_text,
    score_episode,
    score_single_decision,
)

__all__ = [
    "AuditToolError",
    "BUDGET_LEVELS",
    "DATA_DIR",
    "EPISODES_DIR_BY_SIZE",
    "EpisodeSession",
    "LEAD_BUDGET_COST",
    "LEAD_PROFILES",
    "SHARED_NOTE_POOL",
    "TOOL_COSTS",
    "budget_levels_for_size",
    "build_system_prompt",
    "build_user_prompt",
    "compute_budget_utility_curve",
    "episodes_dir_for_size",
    "extract_decisions_from_text",
    "generate_lead_report",
    "lead_budget_cost_for_size",
    "load_episode_files",
    "score_episode",
    "score_single_decision",
]
