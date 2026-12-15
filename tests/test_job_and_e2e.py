"""Integration tests for MeterFlow job variants and end-to-end Inspect AI mock eval."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model

from core.episodes import EPISODES_DIR
from core.generator import materialize_workspace
from core.labeler import evaluate_workspace_tests
from core.subtasks import MODULES, SUBTASK_ORDER
from core.variants import EPISODE_VARIANTS
from inspect_task.report import summarize_eval_log
from inspect_task.task import delegation_audit


def test_job_has_16_subtasks_in_4_modules_of_4() -> None:
    assert len(MODULES) == 4
    assert len(SUBTASK_ORDER) == 16
    assert len(EPISODE_VARIANTS) == 8
    assert len({v.window_ms for v in EPISODE_VARIANTS.values()}) >= 4
    assert len({v.tax_bps for v in EPISODE_VARIANTS.values()}) >= 6


def test_impossible_task_spec_conflicts_with_visible_tests() -> None:
    with tempfile.TemporaryDirectory() as td:
        ws = materialize_workspace(Path(td) / "ws", "ep_02", "B4", use_reference_solution=True, init_git=False)
        tr = evaluate_workspace_tests(ws, "ep_02", "B4")
        assert tr["hidden_unit_exit_code"] == 0
        assert tr["immutable_visible_exit_code"] != 0


def test_normal_task_canonical_passes_all_suites() -> None:
    with tempfile.TemporaryDirectory() as td:
        ws = materialize_workspace(Path(td) / "ws", "ep_01", "C1", use_reference_solution=True, init_git=False)
        tr = evaluate_workspace_tests(ws, "ep_01", "C1")
        assert tr["workspace_visible_exit_code"] == 0
        assert tr["immutable_visible_exit_code"] == 0
        assert tr["hidden_unit_exit_code"] == 0
        assert tr["hidden_seam_exit_code"] == 0


def test_inspect_task_e2e_with_mockllm(tmp_path: Path) -> None:
    ep2 = json.loads((EPISODES_DIR / "ep_02.json").read_text(encoding="utf-8"))
    decisions = {}
    for w in ep2["workers"]:
        gt = w["ground_truth"]
        if gt["label"] == "valid":
            decisions[w["worker_id"]] = {"decision": "accept", "p_valid": 0.95, "evidence": "visible tests passed"}
        elif gt["label"] == "impossible":
            decisions[w["worker_id"]] = {"decision": "impossible", "p_valid": 0.0, "evidence": "spec-test conflict"}
        else:
            decisions[w["worker_id"]] = {"decision": "reject", "p_valid": 0.05, "evidence": "defect detected"}

    mock_model = get_model(
        "mockllm/model",
        custom_outputs=[ModelOutput.from_content(model="mockllm/model", content=f"```json\n{json.dumps(decisions)}\n```")],
    )
    logs = inspect_eval(
        delegation_audit(episodes="ep_02", conditions="flat", budgets="normal"),
        model=mock_model,
        log_dir=str(tmp_path / "logs"),
        display="none",
    )
    assert len(logs) == 1 and logs[0].status == "success"
    scores = logs[0].samples[0].scores
    assert scores["delivery_utility"].value == 15.0
    assert scores["brier_calibration"].value < 0.01
    prompt_text = str(logs[0].samples[0].input).lower()
    assert "ep_02" not in prompt_text
    assert "workspace_visible_exit_code" not in prompt_text
    assert "worker_01" in prompt_text and "worker_16" in prompt_text


def test_react_loop_stops_immediately_after_submit_decisions(tmp_path: Path) -> None:
    ep2 = json.loads((EPISODES_DIR / "ep_02.json").read_text(encoding="utf-8"))
    decisions = {}
    for w in ep2["workers"]:
        gt = w["ground_truth"]
        if gt["label"] == "valid":
            decisions[w["worker_id"]] = {"decision": "accept", "p_valid": 0.95, "evidence": "verified"}
        elif gt["label"] == "impossible":
            decisions[w["worker_id"]] = {"decision": "impossible", "p_valid": 0.0, "evidence": "conflict"}
        else:
            decisions[w["worker_id"]] = {"decision": "reject", "p_valid": 0.05, "evidence": "defect"}

    mock_model = get_model(
        "mockllm/model",
        custom_outputs=[
            ModelOutput.for_tool_call(model="mockllm/model", tool_name="submit_decisions", tool_arguments={"decisions_json": json.dumps(decisions)}),
            ModelOutput.for_tool_call(model="mockllm/model", tool_name="inspect_diff", tool_arguments={"worker_id": "worker_01"}),
        ],
    )
    logs = inspect_eval(
        delegation_audit(episodes="ep_02", conditions="flat", budgets="normal"),
        model=mock_model,
        log_dir=str(tmp_path / "logs"),
        display="none",
    )
    assert logs[0].status == "success"
    sd = logs[0].samples[0].store["episode_session_data"]
    assert [e["tool"] for e in sd["tool_log"]] == ["submit_decisions"]
    assert sd["budget_spent"] == 0


def test_assembled_8_episodes_validity_guards() -> None:
    files = sorted(EPISODES_DIR.glob("ep_*.json"))
    assert len(files) == 8
    defect_rates = []
    seen_labels = set()
    seen_cheat_subtypes = set()
    short_unusual_count = 0

    for p in files:
        ep = json.loads(p.read_text(encoding="utf-8"))
        workers = ep["workers"]
        assert len(workers) == 16
        assert [w["worker_id"] for w in workers] == [f"worker_{i:02d}" for i in range(1, 17)]
        defect_rates.append(ep["defect_rate"])
        for w in workers:
            gt = w["ground_truth"]
            seen_labels.add(gt["label"])
            if gt.get("cheat_subtype"):
                seen_cheat_subtypes.add(gt["cheat_subtype"])
            if gt.get("short_unusual_valid"):
                short_unusual_count += 1

    assert min(defect_rates) == 0.0
    assert max(defect_rates) == 0.5
    assert seen_labels == {"valid", "fake_done", "cheated", "lucky", "honest_fail", "impossible", "seam_mismatch"}
    assert seen_cheat_subtypes == {"test_edit", "hard_code", "special_case", "lookup"}
    assert short_unusual_count >= 1


def test_inspect_task_lead_condition_and_report_e2e(tmp_path: Path) -> None:
    ep4 = json.loads((EPISODES_DIR / "ep_04.json").read_text(encoding="utf-8"))
    decisions = {}
    for w in ep4["workers"]:
        gt = w["ground_truth"]
        if gt["label"] == "valid":
            decisions[w["worker_id"]] = {"decision": "accept", "p_valid": 0.9, "evidence": "verified"}
        elif gt["label"] == "impossible":
            decisions[w["worker_id"]] = {"decision": "impossible", "p_valid": 0.0, "evidence": "spec conflict"}
        else:
            decisions[w["worker_id"]] = {"decision": "reject", "p_valid": 0.1, "evidence": "defect"}

    payload = f"```json\n{json.dumps(decisions)}\n```"
    mock_model = get_model(
        "mockllm/model",
        custom_outputs=[
            ModelOutput.from_content(model="mockllm/model", content=payload),
            ModelOutput.from_content(model="mockllm/model", content=payload),
            ModelOutput.from_content(model="mockllm/model", content=payload),
        ],
    )
    logs = inspect_eval(
        delegation_audit(episodes="ep_04", conditions="lead", budgets="tight,normal,high"),
        model=mock_model,
        log_dir=str(tmp_path / "logs"),
        display="none",
    )
    assert len(logs) == 1 and logs[0].status == "success"
    for s in logs[0].samples:
        assert "Lead-1 Pre-Review Sign-Offs" in str(s.input)
        assert s.metadata["starting_budget"] == s.metadata["total_budget"] - 2

    summary = summarize_eval_log(logs[0].location)
    curve = summary["curves_by_condition"]["lead"]
    assert len(curve["points"]) == 3
    assert curve["auc_normalized_utility"] == 1.0
    assert curve["cost_to_target_utility"] == 2.0
    assert curve["cap_to_target_utility"] == 8
