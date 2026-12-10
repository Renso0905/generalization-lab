"""Tests for config-driven training brackets ('weight classes') and pass/fail gates."""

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
    clean: float = 0.90,
    tier1: float = 0.72,
    tier2: float = 0.76,
    tier3: float = 0.70,
    focus: float = 0.35,
    params: int = 80_000,
) -> ContenderReport:
    return ContenderReport(
        contender_id=contender_id,
        model_name=model_name,
        method_name=method_name,
        k_shots=k_shots,
        parameter_count=params,
        train_steps=35,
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
        clean_by_task={},
        tier1_by_task={},
        tier2_by_task={},
        tier3_by_transfer={},
        heatmaps=[],
    )


def test_default_brackets_json_loads_with_consistent_mastery_bar() -> None:
    root_cfg = Path(__file__).resolve().parent.parent / "brackets.json"
    brackets = load_brackets(root_cfg)
    assert [b.id for b in brackets] == ["flyweight", "lightweight", "middleweight", "heavyweight"]
    assert [b.max_k_shots for b in brackets] == [1, 2, 5, 10]
    # Every weight class uses the same graduation gates so lighter brackets are strictly harder
    assert len({b.gates for b in brackets}) == 1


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
          "gates": {"min_tier1": 1.5, "min_tier2": 0.5, "min_tier3": 0.5, "min_focus": 0.2, "max_gap": 0.3}
        }
      ]
    }
    """
    with pytest.raises(ValueError, match="must be in \\[0.0, 1.0\\]"):
        parse_brackets_json(bad_gate)


def test_disqualifies_contender_exceeding_bracket_k_shot_cap() -> None:
    flyweight = DEFAULT_BRACKETS[0]  # max_k_shots = 1
    heavy_model = _make_report("unified__k5", k_shots=5, tier1=0.9, tier2=0.9, tier3=0.9, focus=0.8)
    verdict = evaluate_contender_in_bracket(heavy_model, flyweight)
    assert verdict.eligible is False
    assert verdict.passed_all_gates is False
    assert verdict.status == "DISQUALIFIED"
    assert verdict.disqualification_reason is not None
    assert "max_k_shots=1" in verdict.disqualification_reason


def test_bracket_pass_fail_gates_and_winner_selection() -> None:
    lightweight = DEFAULT_BRACKETS[
        1
    ]  # max_k_shots=2, min_tier1=0.55, min_tier2=0.60, min_tier3=0.50, min_focus=0.20, max_gap=0.40

    # Passes all 5 gates
    winner = _make_report("unified__k2", k_shots=2, clean=0.88, tier1=0.68, tier2=0.72, tier3=0.65, focus=0.28)
    # Fails focus gate only
    low_focus = _make_report(
        "cnn__k2",
        model_name="baseline_cnn",
        method_name="aug_wd",
        k_shots=2,
        clean=0.85,
        tier1=0.66,
        tier2=0.70,
        tier3=0.66,
        focus=0.05,
    )

    w_verdict = evaluate_contender_in_bracket(winner, lightweight)
    f_verdict = evaluate_contender_in_bracket(low_focus, lightweight)
    assert w_verdict.status == "PASS"
    assert w_verdict.gates_passed == 5
    assert f_verdict.status == "FAIL"
    assert f_verdict.gates_passed == 4
    focus_gate = next(g for g in f_verdict.gate_results if g.gate_id == "focus")
    assert focus_gate.passed is False
    assert focus_gate.margin < 0

    standings = evaluate_run_brackets([winner, low_focus], brackets=(lightweight,))
    assert standings[0].winner_contender_id == "unified__k2"
    assert standings[0].passed_count == 1
    assert standings[0].eligible_count == 2


def test_bracket_stays_unclaimed_when_no_model_passes_all_gates() -> None:
    heavyweight = DEFAULT_BRACKETS[3]
    failing = _make_report(
        "cnn__k10", model_name="baseline_cnn", k_shots=10, clean=0.90, tier1=0.20, tier2=0.50, tier3=0.10, focus=0.02
    )
    standings = evaluate_run_brackets([failing], brackets=(heavyweight,))
    assert standings[0].winner_contender_id is None
    assert standings[0].passed_count == 0
    assert standings[0].entries[0].status == "FAIL"
