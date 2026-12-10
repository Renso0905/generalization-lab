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


DEFAULT_BRACKETS: tuple[BracketSpec, ...] = (
    BracketSpec(
        id="flyweight",
        name="Flyweight (1-Shot)",
        description="Extreme low-data regime: at most 1 training example per concept.",
        max_k_shots=1,
        gates=BracketGates(min_tier1=0.45, min_tier2=0.55, min_tier3=0.40, min_focus=0.15, max_gap=0.45),
    ),
    BracketSpec(
        id="lightweight",
        name="Lightweight (2-Shot)",
        description="Minimal few-shot regime: at most 2 training examples per concept.",
        max_k_shots=2,
        gates=BracketGates(min_tier1=0.55, min_tier2=0.60, min_tier3=0.50, min_focus=0.20, max_gap=0.40),
    ),
    BracketSpec(
        id="middleweight",
        name="Middleweight (5-Shot)",
        description="Compact generalization league: at most 5 training examples per concept.",
        max_k_shots=5,
        gates=BracketGates(min_tier1=0.65, min_tier2=0.65, min_tier3=0.60, min_focus=0.25, max_gap=0.30),
    ),
    BracketSpec(
        id="heavyweight",
        name="Heavyweight (10-Shot)",
        description="Full V1 data ceiling: at most 10 training examples per concept with tight anti-cheating gates.",
        max_k_shots=10,
        gates=BracketGates(min_tier1=0.75, min_tier2=0.75, min_tier3=0.70, min_focus=0.30, max_gap=0.20),
    ),
)


def _validate_unit_float(value: Any, field_name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"Bracket gate '{field_name}' must be a number.")
    fval = float(value)
    if not (0.0 <= fval <= 1.0):
        raise ValueError(f"Bracket gate '{field_name}' must be in [0.0, 1.0], got {fval}.")
    return fval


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


def evaluate_contender_in_bracket(report: ContenderReport, bracket: BracketSpec) -> BracketEntry:
    """Check eligibility and evaluate all pass/fail generalization gates for one contender."""
    disqual_reasons: list[str] = []
    if report.k_shots > bracket.max_k_shots:
        disqual_reasons.append(f"k_shots={report.k_shots} exceeds max_k_shots={bracket.max_k_shots}")
    if bracket.max_params is not None and report.parameter_count > bracket.max_params:
        disqual_reasons.append(f"params={report.parameter_count} exceeds max_params={bracket.max_params}")
    if bracket.max_epochs is not None and report.train_steps > bracket.max_epochs:
        disqual_reasons.append(f"train_steps={report.train_steps} exceeds max_epochs={bracket.max_epochs}")

    eligible = len(disqual_reasons) == 0
    g = bracket.gates
    gate_results = (
        GateResult(
            gate_id="tier1",
            label="Tier 1 Anti-Cheat",
            actual=round(report.tier1_macro, 4),
            threshold=g.min_tier1,
            comparator=">=",
            passed=report.tier1_macro >= g.min_tier1,
            margin=round(report.tier1_macro - g.min_tier1, 4),
        ),
        GateResult(
            gate_id="tier2",
            label="Tier 2 Novelty",
            actual=round(report.tier2_abstention_acc, 4),
            threshold=g.min_tier2,
            comparator=">=",
            passed=report.tier2_abstention_acc >= g.min_tier2,
            margin=round(report.tier2_abstention_acc - g.min_tier2, 4),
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
            label="Generalization Gap",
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
