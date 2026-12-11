"""Config-driven training brackets ('weight classes') and pass/fail generalization gates."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from engine.eval.metrics import ContenderReport


@dataclass(frozen=True)
class BracketGates:
    """Minimum generalization thresholds required to pass/win a training bracket."""

    min_tier1: float
    min_tier2: float
    min_tier3: float
    min_focus: float
    max_gap: float
    tier1_scope: str = "per_task"  # "per_task" | "overall"
    tier2_scope: str = "per_task"  # "per_task" | "overall"


@dataclass(frozen=True)
class BracketSpec:
    """Definition of one training-budget bracket ('weight class')."""

    id: str
    name: str
    description: str
    max_k_shots: int
    gates: BracketGates
    max_params: int | None = None
    max_epochs: int | None = None


@dataclass(frozen=True)
class GateResult:
    """Result of evaluating a single pass/fail gate on one contender."""

    gate_id: str
    label: str
    actual: float
    threshold: float
    comparator: str  # ">=" or "<="
    passed: bool
    margin: float  # positive means cleared threshold, negative means missed
    detail: str | None = None
    tasks_passed: int | None = None
    tasks_total: int | None = None


@dataclass(frozen=True)
class BracketEntry:
    """Evaluation verdict for one contender inside a specific bracket."""

    contender_id: str
    model_name: str
    method_name: str
    k_shots: int
    parameter_count: int
    eligible: bool
    disqualification_reason: str | None
    passed_all_gates: bool
    status: str  # "PASS" | "FAIL" | "DISQUALIFIED"
    gates_passed: int
    gates_total: int
    composite_score: float
    gate_results: tuple[GateResult, ...]
    epochs: int = 0


@dataclass(frozen=True)
class BracketStandings:
    """Ranked standings and winner verdict for one training bracket."""

    bracket: BracketSpec
    winner_contender_id: str | None
    passed_count: int
    eligible_count: int
    entries: tuple[BracketEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "bracket": asdict(self.bracket),
            "winner_contender_id": self.winner_contender_id,
            "passed_count": self.passed_count,
            "eligible_count": self.eligible_count,
            "entries": [
                {
                    **asdict(entry),
                    "gate_results": [asdict(g) for g in entry.gate_results],
                }
                for entry in self.entries
            ],
        }


DEFAULT_GATES = BracketGates(
    min_tier1=0.80,
    min_tier2=0.80,
    min_tier3=0.65,
    min_focus=0.20,
    max_gap=0.30,
    tier1_scope="per_task",
    tier2_scope="per_task",
)

DEFAULT_BRACKETS: tuple[BracketSpec, ...] = (
    BracketSpec(
        id="lightweight",
        name="Lightweight",
        description=(
            "Pass the full mastery exam (every task >= 80% on Tier 1 and Tier 2) "
            "using at most 2 examples per concept and 15 training epochs."
        ),
        max_k_shots=2,
        max_epochs=15,
        gates=DEFAULT_GATES,
    ),
    BracketSpec(
        id="middleweight",
        name="Middleweight",
        description=(
            "Pass the full mastery exam (every task >= 80% on Tier 1 and Tier 2) "
            "using at most 5 examples per concept and 35 training epochs."
        ),
        max_k_shots=5,
        max_epochs=35,
        gates=DEFAULT_GATES,
    ),
    BracketSpec(
        id="heavyweight",
        name="Heavyweight",
        description=(
            "Pass the full mastery exam (every task >= 80% on Tier 1 and Tier 2) "
            "using at most 10 examples per concept and 70 training epochs."
        ),
        max_k_shots=10,
        max_epochs=70,
        gates=DEFAULT_GATES,
    ),
)


def _validate_unit_float(value: Any, field_name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"Bracket gate '{field_name}' must be a number.")
    fval = float(value)
    if not (0.0 <= fval <= 1.0):
        raise ValueError(f"Bracket gate '{field_name}' must be in [0.0, 1.0], got {fval}.")
    return fval


def _validate_gate_scope(value: Any, field_name: str, default: str = "per_task") -> str:
    if value is None:
        return default
    if value not in {"per_task", "overall"}:
        raise ValueError(f"Bracket gate '{field_name}' must be 'per_task' or 'overall', got {value!r}.")
    return str(value)


def parse_brackets_json(raw_text: str) -> tuple[BracketSpec, ...]:
    """Parse and strictly validate a brackets.json configuration string."""
    data = json.loads(raw_text)
    if not isinstance(data, dict) or not isinstance(data.get("brackets"), list) or not data["brackets"]:
        raise ValueError("brackets.json must contain a non-empty 'brackets' array.")

    seen_ids: set[str] = set()
    parsed: list[BracketSpec] = []
    for item in data["brackets"]:
        if not isinstance(item, dict):
            raise ValueError("Each bracket entry must be a JSON object.")
        bid = str(item.get("id", "")).strip()
        name = str(item.get("name", "")).strip()
        if not bid or not name:
            raise ValueError("Every bracket requires non-empty 'id' and 'name'.")
        if bid in seen_ids:
            raise ValueError(f"Duplicate bracket id '{bid}'.")
        seen_ids.add(bid)

        max_k = item.get("max_k_shots")
        if not isinstance(max_k, int) or isinstance(max_k, bool) or max_k < 1:
            raise ValueError(f"Bracket '{bid}' requires integer max_k_shots >= 1.")

        max_params = item.get("max_params")
        if max_params is not None and (
            not isinstance(max_params, int) or isinstance(max_params, bool) or max_params < 1
        ):
            raise ValueError(f"Bracket '{bid}' max_params must be a positive integer when set.")

        max_epochs = item.get("max_epochs")
        if max_epochs is not None and (
            not isinstance(max_epochs, int) or isinstance(max_epochs, bool) or max_epochs < 1
        ):
            raise ValueError(f"Bracket '{bid}' max_epochs must be a positive integer when set.")

        gates_raw = item.get("gates")
        if not isinstance(gates_raw, dict):
            raise ValueError(f"Bracket '{bid}' requires a 'gates' object.")

        gates = BracketGates(
            min_tier1=_validate_unit_float(gates_raw.get("min_tier1"), f"{bid}.gates.min_tier1"),
            min_tier2=_validate_unit_float(gates_raw.get("min_tier2"), f"{bid}.gates.min_tier2"),
            min_tier3=_validate_unit_float(gates_raw.get("min_tier3"), f"{bid}.gates.min_tier3"),
            min_focus=_validate_unit_float(gates_raw.get("min_focus"), f"{bid}.gates.min_focus"),
            max_gap=_validate_unit_float(gates_raw.get("max_gap"), f"{bid}.gates.max_gap"),
            tier1_scope=_validate_gate_scope(gates_raw.get("tier1_scope"), f"{bid}.gates.tier1_scope"),
            tier2_scope=_validate_gate_scope(gates_raw.get("tier2_scope"), f"{bid}.gates.tier2_scope"),
        )
        parsed.append(
            BracketSpec(
                id=bid,
                name=name,
                description=str(item.get("description", "")).strip(),
                max_k_shots=max_k,
                gates=gates,
                max_params=max_params,
                max_epochs=max_epochs,
            )
        )

    return tuple(sorted(parsed, key=lambda b: b.max_k_shots))


def load_brackets(config_path: str | Path | None = None) -> tuple[BracketSpec, ...]:
    """Load brackets from an explicit JSON path, local brackets.json, or built-in defaults."""
    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Brackets config not found: {path}")
        return parse_brackets_json(path.read_text(encoding="utf-8"))

    default_path = Path("brackets.json")
    if default_path.exists():
        return parse_brackets_json(default_path.read_text(encoding="utf-8"))
    return DEFAULT_BRACKETS


def composite_generalization_score(report: ContenderReport) -> float:
    """Weighted generalization score emphasizing Tier 1 anti-cheating, Tier 2 novelty, and Tier 3 transfer."""
    return round(
        0.35 * report.tier1_macro + 0.25 * report.tier2_abstention_acc + 0.40 * report.tier3_macro,
        4,
    )


def _evaluate_tier_gate(
    gate_id: str,
    label_base: str,
    by_task: dict[str, float],
    macro_value: float,
    threshold: float,
    scope: str,
) -> GateResult:
    """Evaluate a tier gate either across every task individually ('per_task') or on overall macro ('overall')."""
    if scope == "per_task":
        if not by_task:
            return GateResult(
                gate_id=gate_id,
                label=f"{label_base} (Every Task)",
                actual=0.0,
                threshold=threshold,
                comparator=">=",
                passed=False,
                margin=round(0.0 - threshold, 4),
                detail="No per-task scores available",
                tasks_passed=0,
                tasks_total=0,
            )
        weakest_task, weakest_val = min(by_task.items(), key=lambda kv: (kv[1], kv[0]))
        tasks_passed = sum(1 for v in by_task.values() if v >= threshold)
        tasks_total = len(by_task)
        return GateResult(
            gate_id=gate_id,
            label=f"{label_base} (Every Task)",
            actual=round(weakest_val, 4),
            threshold=threshold,
            comparator=">=",
            passed=weakest_val >= threshold,
            margin=round(weakest_val - threshold, 4),
            detail=(
                f"{tasks_passed}/{tasks_total} tasks >= {threshold * 100:.0f}% "
                f"(weakest: {weakest_task} {weakest_val * 100:.1f}%)"
            ),
            tasks_passed=tasks_passed,
            tasks_total=tasks_total,
        )

    return GateResult(
        gate_id=gate_id,
        label=label_base,
        actual=round(macro_value, 4),
        threshold=threshold,
        comparator=">=",
        passed=macro_value >= threshold,
        margin=round(macro_value - threshold, 4),
    )


def evaluate_contender_in_bracket(report: ContenderReport, bracket: BracketSpec) -> BracketEntry:
    """Check eligibility and evaluate all pass/fail generalization gates for one contender."""
    disqual_reasons: list[str] = []
    report_epochs = report.epochs if report.epochs > 0 else report.train_steps
    if report.k_shots > bracket.max_k_shots:
        disqual_reasons.append(f"k_shots={report.k_shots} exceeds max_k_shots={bracket.max_k_shots}")
    if bracket.max_params is not None and report.parameter_count > bracket.max_params:
        disqual_reasons.append(f"params={report.parameter_count} exceeds max_params={bracket.max_params}")
    if bracket.max_epochs is not None and report_epochs > bracket.max_epochs:
        disqual_reasons.append(f"epochs={report_epochs} exceeds max_epochs={bracket.max_epochs}")

    eligible = len(disqual_reasons) == 0
    g = bracket.gates
    gate_results = (
        _evaluate_tier_gate(
            gate_id="tier1",
            label_base="Tier 1 Anti-Cheat",
            by_task=report.tier1_by_task,
            macro_value=report.tier1_macro,
            threshold=g.min_tier1,
            scope=g.tier1_scope,
        ),
        _evaluate_tier_gate(
            gate_id="tier2",
            label_base="Tier 2 Novelty",
            by_task=report.tier2_by_task,
            macro_value=report.tier2_abstention_acc,
            threshold=g.min_tier2,
            scope=g.tier2_scope,
        ),
        GateResult(
            gate_id="tier3",
            label="Tier 3 Transfer",
            actual=round(report.tier3_macro, 4),
            threshold=g.min_tier3,
            comparator=">=",
            passed=report.tier3_macro >= g.min_tier3,
            margin=round(report.tier3_macro - g.min_tier3, 4),
        ),
        GateResult(
            gate_id="focus",
            label="Focus Score",
            actual=round(report.mean_focus_score, 4),
            threshold=g.min_focus,
            comparator=">=",
            passed=report.mean_focus_score >= g.min_focus,
            margin=round(report.mean_focus_score - g.min_focus, 4),
        ),
        GateResult(
            gate_id="gap",
            label="Generalization Drop",
            actual=round(report.generalization_gap, 4),
            threshold=g.max_gap,
            comparator="<=",
            passed=report.generalization_gap <= g.max_gap,
            margin=round(g.max_gap - report.generalization_gap, 4),
        ),
    )

    gates_passed = sum(1 for gr in gate_results if gr.passed)
    passed_all = eligible and gates_passed == len(gate_results)
    if not eligible:
        status = "DISQUALIFIED"
    elif passed_all:
        status = "PASS"
    else:
        status = "FAIL"

    return BracketEntry(
        contender_id=report.contender_id,
        model_name=report.model_name,
        method_name=report.method_name,
        k_shots=report.k_shots,
        parameter_count=report.parameter_count,
        eligible=eligible,
        disqualification_reason="; ".join(disqual_reasons) if disqual_reasons else None,
        passed_all_gates=passed_all,
        status=status,
        gates_passed=gates_passed,
        gates_total=len(gate_results),
        composite_score=composite_generalization_score(report),
        gate_results=gate_results,
        epochs=report_epochs,
    )


def evaluate_run_brackets(
    reports: list[ContenderReport],
    brackets: tuple[BracketSpec, ...] = DEFAULT_BRACKETS,
) -> list[BracketStandings]:
    """Evaluate all contenders against every training bracket and rank eligible contenders.

    Each model+method family is represented by its best eligible k-shot run inside each bracket
    so a lower-shot model can legitimately compete upward into heavier brackets if it outperforms
    heavier-shot entries.
    """
    standings_list: list[BracketStandings] = []

    for bracket in brackets:
        # Pick the best eligible run per (model_name, method_name) inside this bracket
        best_by_family: dict[tuple[str, str], BracketEntry] = {}
        for report in reports:
            entry = evaluate_contender_in_bracket(report, bracket)
            if not entry.eligible:
                continue
            family = (entry.model_name, entry.method_name)
            prev = best_by_family.get(family)
            if prev is None or _entry_rank_key(entry) > _entry_rank_key(prev):
                best_by_family[family] = entry

        ranked = sorted(best_by_family.values(), key=_entry_rank_key, reverse=True)
        passed_entries = [e for e in ranked if e.passed_all_gates]
        winner_id = passed_entries[0].contender_id if passed_entries else None

        standings_list.append(
            BracketStandings(
                bracket=bracket,
                winner_contender_id=winner_id,
                passed_count=len(passed_entries),
                eligible_count=len(ranked),
                entries=tuple(ranked),
            )
        )

    return standings_list


def _entry_rank_key(entry: BracketEntry) -> tuple[int, int, float, int]:
    """Rank PASS ahead of FAIL, then more gates passed, then composite score, then fewer shots."""
    return (
        1 if entry.passed_all_gates else 0,
        entry.gates_passed,
        entry.composite_score,
        -entry.k_shots,
    )
