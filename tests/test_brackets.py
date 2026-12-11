"""Tests for 3 dual-cap training brackets ('weight classes') and pass/fail gates."""

from pathlib import Path

import pytest

from engine.brackets import (
    DEFAULT_BRACKETS,
    evaluate_contender_in_bracket,
    evaluate_run_brackets,
    load_brackets,
    parse_brackets_json,
)
from engine.eval.metrics import ContenderReport


def _make_report(
    contender_id: str,
    model_name: str = "unified_proto",
    method_name: str = "supcon_focus",
    k_shots: int = 2,
    train_steps: int = 15,
    epochs: int = 0,
    clean: float = 0.90,
    tier1: float = 0.85,
    tier2: float = 0.85,
    tier3: float = 0.70,
    focus: float = 0.35,
    params: int = 80_000,
    tier1_by_task: dict[str, float] | None = None,
    tier2_by_task: dict[str, float] | None = None,
) -> ContenderReport:
    tasks = ("tact", "listener", "mand", "tracking", "matching", "mutual", "combinatorial")
    t1_map = {t: tier1 for t in tasks} if tier1_by_task is None else tier1_by_task
    t2_map = {t: tier2 for t in tasks} if tier2_by_task is None else tier2_by_task
    return ContenderReport(
        contender_id=contender_id,
        model_name=model_name,
        method_name=method_name,
        k_shots=k_shots,
        parameter_count=params,
        train_steps=train_steps,
        train_time_sec=1.5,
        inference_ms_per_sample=0.9,
        clean_macro=clean,
        tier1_macro=tier1,
        generalization_gap=round(clean - tier1, 4),
        trap_capture_rate=0.2,
        tier2_abstention_acc=tier2,
        tier2_ood_auroc=0.88,
        tier3_macro=tier3,
        mean_focus_score=focus,
        mand_lock_focus_score=focus * 0.8,
        clean_by_task={t: clean for t in tasks},
        tier1_by_task=t1_map,
        tier2_by_task=t2_map,
        tier3_by_transfer={},
        heatmaps=[],
        epochs=epochs if epochs > 0 else train_steps,
    )


def test_default_brackets_json_loads_3_dual_cap_classes_with_per_task_80_bar() -> None:
    root_cfg = Path(__file__).resolve().parent.parent / "brackets.json"
    brackets = load_brackets(root_cfg)
    assert [b.id for b in brackets] == ["lightweight", "middleweight", "heavyweight"]
    assert [b.max_k_shots for b in brackets] == [2, 5, 10]
    assert [b.max_epochs for b in brackets] == [15, 35, 70]
    assert len({b.gates for b in brackets}) == 1
    assert brackets[0].gates.min_tier1 == pytest.approx(0.80)
    assert brackets[0].gates.tier1_scope == "per_task"
    assert brackets[0].gates.min_tier2 == pytest.approx(0.80)
    assert brackets[0].gates.tier2_scope == "per_task"
    assert brackets[0].gates.min_tier3 == pytest.approx(0.65)


def test_parse_brackets_rejects_invalid_thresholds_and_duplicates() -> None:
    with pytest.raises(ValueError, match="non-empty 'brackets'"):
        parse_brackets_json('{"brackets": []}')

    bad_gate = """
    {
      "brackets": [
        {
          "id": "b1",
          "name": "Bad",
          "max_k_shots": 2,
          "max_epochs": 15,
          "gates": {"min_tier1": 1.5, "min_tier2": 0.5, "min_tier3": 0.5, "min_focus": 0.2, "max_gap": 0.3}
        }
      ]
    }
    """
    with pytest.raises(ValueError, match="must be in \\[0.0, 1.0\\]"):
        parse_brackets_json(bad_gate)


def test_disqualifies_contender_exceeding_k_shots_or_epochs_cap() -> None:
    lightweight = DEFAULT_BRACKETS[0]  # max_k_shots = 2, max_epochs = 15

    too_many_shots = _make_report("unified__k5__e15", k_shots=5, train_steps=15)
    v_shots = evaluate_contender_in_bracket(too_many_shots, lightweight)
    assert v_shots.eligible is False
    assert v_shots.status == "DISQUALIFIED"
    assert v_shots.disqualification_reason is not None
    assert "max_k_shots=2" in v_shots.disqualification_reason

    too_many_epochs = _make_report("unified__k2__e35", k_shots=2, train_steps=35)
    v_epochs = evaluate_contender_in_bracket(too_many_epochs, lightweight)
    assert v_epochs.eligible is False
    assert v_epochs.status == "DISQUALIFIED"
    assert v_epochs.disqualification_reason is not None
    assert "max_epochs=15" in v_epochs.disqualification_reason


def test_bracket_pass_fail_gates_and_winner_selection() -> None:
    lightweight = DEFAULT_BRACKETS[0]  # max_k_shots=2, max_epochs=15

    winner = _make_report(
        "unified__k2__e15", k_shots=2, train_steps=15, clean=0.92, tier1=0.84, tier2=0.82, tier3=0.68, focus=0.28
    )
    low_focus = _make_report(
        "cnn__k2__e15",
        model_name="baseline_cnn",
        method_name="aug_wd",
        k_shots=2,
        train_steps=15,
        clean=0.90,
        tier1=0.82,
        tier2=0.82,
        tier3=0.66,
        focus=0.05,
    )

    w_verdict = evaluate_contender_in_bracket(winner, lightweight)
    f_verdict = evaluate_contender_in_bracket(low_focus, lightweight)
    assert w_verdict.status == "PASS"
    assert w_verdict.gates_passed == 5
    assert w_verdict.gate_results[0].tasks_passed == 7
    assert w_verdict.gate_results[0].tasks_total == 7
    assert f_verdict.status == "FAIL"
    assert f_verdict.gates_passed == 4

    standings = evaluate_run_brackets([winner, low_focus], brackets=(lightweight,))
    assert standings[0].winner_contender_id == "unified__k2__e15"
    assert standings[0].passed_count == 1
    assert standings[0].eligible_count == 2


def test_per_task_tier1_and_tier2_gates_reject_single_weak_task_and_empty_maps() -> None:
    heavyweight = DEFAULT_BRACKETS[2]
    # High overall averages (>85%), but ONE task fails 80% in Tier 1 and ONE fails in Tier 2
    skewed = _make_report(
        "unified__k10__e70",
        k_shots=10,
        train_steps=70,
        clean=0.95,
        tier1=0.88,
        tier2=0.87,
        tier3=0.72,
        focus=0.35,
        tier1_by_task={
            "tact": 0.45,
            "listener": 0.95,
            "mand": 0.95,
            "tracking": 1.0,
            "matching": 0.95,
            "mutual": 0.92,
            "combinatorial": 0.92,
        },
        tier2_by_task={
            "tact": 0.90,
            "listener": 1.0,
            "mand": 0.90,
            "tracking": 0.90,
            "matching": 0.90,
            "mutual": 0.90,
            "combinatorial": 0.60,
        },
    )
    verdict = evaluate_contender_in_bracket(skewed, heavyweight)
    assert verdict.status == "FAIL"
    t1_gate = verdict.gate_results[0]
    t2_gate = verdict.gate_results[1]
    assert t1_gate.passed is False
    assert t1_gate.actual == pytest.approx(0.45)
    assert t1_gate.tasks_passed == 6 and t1_gate.tasks_total == 7
    assert t1_gate.detail is not None and "tact" in t1_gate.detail
    assert t2_gate.passed is False
    assert t2_gate.actual == pytest.approx(0.60)
    assert t2_gate.tasks_passed == 6 and t2_gate.tasks_total == 7
    assert t2_gate.detail is not None and "combinatorial" in t2_gate.detail

    # Missing per-task maps must fail (never fall back to macro and falsely pass)
    missing = _make_report(
        "missing__k10__e70",
        k_shots=10,
        train_steps=70,
        tier1=0.95,
        tier2=0.95,
        tier3=0.80,
        focus=0.50,
        tier1_by_task={},
        tier2_by_task={},
    )
    m_verdict = evaluate_contender_in_bracket(missing, heavyweight)
    assert m_verdict.status == "FAIL"
    assert m_verdict.gate_results[0].passed is False
    assert m_verdict.gate_results[1].passed is False


def test_default_eval_episodes_is_80() -> None:
    from engine.config import LabConfig

    assert LabConfig().eval_episodes_per_split == 80


def test_bracket_checks_epochs_separately_from_mini_batch_train_steps() -> None:
    lightweight = DEFAULT_BRACKETS[0]  # max_k_shots=2, max_epochs=15
    minibatch_ok = _make_report("phase2__k2__e15", k_shots=2, epochs=15, train_steps=120)
    verdict = evaluate_contender_in_bracket(minibatch_ok, lightweight)
    assert verdict.eligible is True
    assert verdict.status == "PASS"
    assert verdict.epochs == 15

    too_many_ep = _make_report("phase2__k2__e20", k_shots=2, epochs=20, train_steps=160)
    v2 = evaluate_contender_in_bracket(too_many_ep, lightweight)
    assert v2.eligible is False
    assert v2.status == "DISQUALIFIED"
    assert v2.disqualification_reason is not None
    assert "epochs=20" in v2.disqualification_reason


def test_bracket_stays_unclaimed_when_no_model_passes_all_gates() -> None:
    heavyweight = DEFAULT_BRACKETS[2]
    failing = _make_report(
        "cnn__k10__e70",
        model_name="baseline_cnn",
        k_shots=10,
        train_steps=70,
        clean=0.90,
        tier1=0.20,
        tier2=0.50,
        tier3=0.10,
        focus=0.02,
    )
    standings = evaluate_run_brackets([failing], brackets=(heavyweight,))
    assert standings[0].winner_contender_id is None
    assert standings[0].passed_count == 0
    assert standings[0].entries[0].status == "FAIL"
