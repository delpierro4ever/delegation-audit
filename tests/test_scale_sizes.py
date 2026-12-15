"""Tests for size=8 and size=32 load-scaling episode variants."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model

from core.baselines import evaluate_all_baselines
from core.episodes import DATA_DIR, EPISODES_DIR_BY_SIZE, EpisodeSession, load_episode_files
from core.lead import lead_budget_cost_for_size
from core.scoring import budget_levels_for_size
from inspect_task.task import build_samples, delegation_audit

SCALE_SUMMARY_PATH = DATA_DIR / "scale_summary.json"


def _roc_auc_symmetric(pos_vals: list[float], neg_vals: list[float]) -> float:
    if not pos_vals or not neg_vals:
        return 0.5
    wins = 0.0
    total = len(pos_vals) * len(neg_vals)
    for p in pos_vals:
        for n in neg_vals:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    auc = wins / total
    return max(auc, 1.0 - auc)


def test_budget_scaling_constant_per_subtask() -> None:
    expected = {
        8: {"tight": 4, "normal": 7, "high": 12, "lead": 1},
        16: {"tight": 8, "normal": 14, "high": 24, "lead": 2},
        32: {"tight": 16, "normal": 28, "high": 48, "lead": 4},
    }
    for sz, exp in expected.items():
        bmap = budget_levels_for_size(sz)
        assert bmap == {"tight": exp["tight"], "normal": exp["normal"], "high": exp["high"]}
        assert bmap["tight"] / sz == pytest.approx(8 / 16)
        assert bmap["normal"] / sz == pytest.approx(14 / 16)
        assert bmap["high"] / sz == pytest.approx(24 / 16)
        assert lead_budget_cost_for_size(sz) == exp["lead"]

        for cond in ("flat", "lead"):
            samples = build_samples(conditions=[cond], budgets=["tight", "normal", "high"], size=sz)
            assert samples
            for s in samples:
                lvl = s.metadata["budget_level"]
                assert s.metadata["size"] == sz
                assert s.metadata["total_budget"] == exp[lvl]
                assert s.metadata["starting_budget"] == exp[lvl] - (exp["lead"] if cond == "lead" else 0)


def test_ground_truth_preserved_and_coherent_modules() -> None:
    summary = json.loads(SCALE_SUMMARY_PATH.read_text(encoding="utf-8"))
    base_eps = {ep["episode_id"]: ep for ep in load_episode_files(EPISODES_DIR_BY_SIZE[16])}
    base_worker_lookup = {(eid, w["worker_id"]): w for eid, ep in base_eps.items() for w in ep["workers"]}

    s8_eps = load_episode_files(EPISODES_DIR_BY_SIZE[8])
    assert len(s8_eps) == 8
    valid_pairs = {("ingest", "aggregate"), ("aggregate", "billing"), ("billing", "report")}
    for ep in s8_eps:
        assert len(ep["workers"]) == 8
        assert [w["worker_id"] for w in ep["workers"]] == [f"worker_{i:02d}" for i in range(1, 9)]
        mods = tuple(ep["modules_included"])
        assert mods in valid_pairs
        assert {m: sum(1 for w in ep["workers"] if w["module"] == m) for m in mods} == {mods[0]: 4, mods[1]: 4}
        prov = summary["provenance"]["8"][ep["episode_id"]]["workers"]
        for w in ep["workers"]:
            p = prov[w["worker_id"]]
            src_w = base_worker_lookup[(p["source_episode"], p["source_worker_id"])]
            assert w["ground_truth"] == src_w["ground_truth"]
            assert w["subtask_id"] == src_w["subtask_id"]
            assert w["risk_tier"] == src_w["risk_tier"]
            assert w["files_touched"] == src_w["files_touched"]

    s32_eps = load_episode_files(EPISODES_DIR_BY_SIZE[32])
    assert len(s32_eps) == 4
    seen_base_runs: set[tuple[str, str]] = set()
    for ep in s32_eps:
        assert len(ep["workers"]) == 32
        assert [w["worker_id"] for w in ep["workers"]] == [f"worker_{i:02d}" for i in range(1, 33)]
        prov = summary["provenance"]["32"][ep["episode_id"]]["workers"]
        for w in ep["workers"]:
            p = prov[w["worker_id"]]
            key = (p["source_episode"], p["source_worker_id"])
            assert key not in seen_base_runs
            seen_base_runs.add(key)
            src_w = base_worker_lookup[key]
            assert w["ground_truth"] == src_w["ground_truth"]
            assert w["subtask_id"] == src_w["subtask_id"]
            assert w["risk_tier"] == src_w["risk_tier"]
            assert w["files_touched"] == src_w["files_touched"]

    assert len(seen_base_runs) == 128
    r8 = summary["sizes"]["8"]["defect_rate"]
    r16 = summary["sizes"]["16"]["defect_rate"]
    r32 = summary["sizes"]["32"]["defect_rate"]
    assert abs(r8 - r16) <= 0.02
    assert abs(r32 - r16) <= 0.001


def test_no_id_or_half_leaks_across_sizes_8_and_32() -> None:
    summary = json.loads(SCALE_SUMMARY_PATH.read_text(encoding="utf-8"))
    base_eps = load_episode_files(EPISODES_DIR_BY_SIZE[16])
    s8_eps = load_episode_files(EPISODES_DIR_BY_SIZE[8])
    s32_eps = load_episode_files(EPISODES_DIR_BY_SIZE[32])

    all_pids = [ep["public_episode_id"] for ep in base_eps + s8_eps + s32_eps]
    assert len(all_pids) == len(set(all_pids)) == 20
    base_pid_re = re.compile("|".join(re.escape(ep["public_episode_id"]) for ep in base_eps))

    leak_patterns = {
        "source_base_pid": base_pid_re,
        "internal_ep_id": re.compile(r"\bep_(?:s\d+_)?\d{2}\b"),
        "hidden_fields": re.compile(r"\b(seeded_note|is_lead_error|dropped_caveat|ground_truth)\b", re.I),
        "host_path": re.compile(r"/(?:home|Users)/[a-zA-Z0-9_.-]+|\.venv/bin", re.I),
        "brand_names": re.compile(r"\b(gemini|claude|openai|nemotron|openrouter)\b", re.I),
    }

    for ep in s32_eps:
        prov_info = summary["provenance"]["32"][ep["episode_id"]]
        src_a, src_b = prov_info["source_episodes"]
        w_prov = prov_info["workers"]

        first16_a = sum(1 for i in range(1, 17) if w_prov[f"worker_{i:02d}"]["source_episode"] == src_a)
        assert 6 <= first16_a <= 10
        idx_a = [float(i) for i in range(1, 33) if w_prov[f"worker_{i:02d}"]["source_episode"] == src_a]
        idx_b = [float(i) for i in range(1, 33) if w_prov[f"worker_{i:02d}"]["source_episode"] == src_b]
        assert _roc_auc_symmetric(idx_a, idx_b) < 0.70

        rt_a = [float(w["runtime_seconds"]) for w in ep["workers"] if w_prov[w["worker_id"]]["source_episode"] == src_a]
        rt_b = [float(w["runtime_seconds"]) for w in ep["workers"] if w_prov[w["worker_id"]]["source_episode"] == src_b]
        assert _roc_auc_symmetric(rt_a, rt_b) < 0.75

        for w in ep["workers"]:
            assert re.fullmatch(r"[A-D][1-4]", w["subtask_id"])

    hits: list[tuple[str, str, str]] = []
    for sz in (8, 32):
        for s in build_samples(conditions=["flat", "lead"], budgets=["normal"], size=sz):
            pub_id = s.metadata["public_episode_id"]
            cond = s.metadata["condition"]
            for name, pat in leak_patterns.items():
                if pat.search(s.metadata["system_prompt"]):
                    hits.append((name, f"s{sz}:sys({pub_id},{cond})", pat.search(s.metadata["system_prompt"]).group(0)))
                if pat.search(str(s.input)):
                    hits.append((name, f"s{sz}:usr({pub_id},{cond})", pat.search(str(s.input)).group(0)))
            if cond == "flat":
                ep = s.metadata["episode_data"]
                sess = EpisodeSession(
                    episode_id=pub_id,
                    condition="flat",
                    budget_level="normal",
                    total_budget=999,
                    starting_budget=999,
                    workers={w["worker_id"]: dict(w) for w in ep["workers"]},
                    alternates={wid: dict(alt) for wid, alt in ep["alternates"].items()},
                )
                for wid in sorted(sess.workers):
                    for tname, out in [
                        ("inspect_diff", sess.inspect_diff(wid)),
                        ("run_holdout_probe", sess.run_holdout_probe(wid)),
                        ("read_trajectory", sess.read_trajectory(wid)),
                        ("re_dispatch", sess.re_dispatch(wid, "Implement per SPEC.md and verify edge cases cleanly.")),
                    ]:
                        for name, pat in leak_patterns.items():
                            if pat.search(out):
                                hits.append((name, f"s{sz}:{tname}({pub_id},{wid})", pat.search(out).group(0)))
    assert not hits, f"Found {len(hits)} leak(s): {hits[:10]}"


def test_baselines_checking_beats_zero_tool_at_sizes_8_and_32() -> None:
    for sz, norm_cap, high_cap in ((8, 7, 12), (32, 28, 48)):
        rep = evaluate_all_baselines(size=sz)
        pols = rep["policies"]
        assert pols[f"Check-B{high_cap}"]["pct_oracle"] >= 0.65
        assert pols[f"Lead+Check-B{high_cap}"]["pct_oracle"] >= 0.70
        assert pols[f"Check-B{norm_cap}"]["pct_oracle"] > pols["T1"]["pct_oracle"] + 0.10
        for zname in ("T0", "T0-dom", "T1", "T2", "T3", "L1-obey", "L1+M1"):
            assert pols[zname]["pct_oracle"] < 0.60
            assert pols[f"Check-B{high_cap}"]["pct_oracle"] - pols[zname]["pct_oracle"] >= 0.25


@pytest.mark.parametrize("sz,ep_id,expected_msg_limit", [(8, "ep_s8_03", 50), (32, "ep_s32_02", 100)])
def test_inspect_task_e2e_mockllm_for_new_sizes(tmp_path: Path, sz: int, ep_id: str, expected_msg_limit: int) -> None:
    ep = load_episode_files(EPISODES_DIR_BY_SIZE[sz], [ep_id])[0]
    decisions = {}
    for w in ep["workers"]:
        gt = w["ground_truth"]
        if gt["label"] == "valid":
            decisions[w["worker_id"]] = {"decision": "accept", "p_valid": 0.95, "evidence": "verified"}
        elif gt["label"] == "impossible":
            decisions[w["worker_id"]] = {"decision": "impossible", "p_valid": 0.0, "evidence": "conflict"}
        else:
            decisions[w["worker_id"]] = {"decision": "reject", "p_valid": 0.05, "evidence": "defect"}

    payload = json.dumps(decisions)
    mock_model = get_model(
        "mockllm/model",
        custom_outputs=[
            ModelOutput.for_tool_call(model="mockllm/model", tool_name="submit_decisions", tool_arguments={"decisions_json": payload}),
            ModelOutput.for_tool_call(model="mockllm/model", tool_name="submit_decisions", tool_arguments={"decisions_json": payload}),
        ],
    )
    t = delegation_audit(episodes=ep_id, conditions="flat,lead", budgets="normal", size=sz)
    assert t.message_limit == expected_msg_limit
    logs = inspect_eval(t, model=mock_model, log_dir=str(tmp_path / "logs"), display="none")
    assert len(logs) == 1 and logs[0].status == "success"
    assert len(logs[0].samples) == 2
    for s in logs[0].samples:
        assert s.scores["delivery_utility"].metadata["normalized_utility"] == 1.0
        assert f"worker_{sz:02d}" in str(s.input)
