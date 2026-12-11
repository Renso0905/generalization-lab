import type {
  BracketEntry,
  BracketGateResult,
  BracketSpec,
  BracketStandings,
  ContenderReport,
  HeatmapRecord,
  LearningCurveSeries,
  RunSummary,
} from './types';

const SHARED_MASTERY_GATES = {
  min_tier1: 0.65,
  min_tier2: 0.65,
  min_tier3: 0.65,
  min_focus: 0.2,
  max_gap: 0.3,
};

export const DEFAULT_BRACKETS: BracketSpec[] = [
  {
    id: 'flyweight',
    name: 'Flyweight (1-Shot)',
    description: 'Pass the full mastery exam using at most 1 training example per concept.',
    max_k_shots: 1,
    gates: SHARED_MASTERY_GATES,
  },
  {
    id: 'lightweight',
    name: 'Lightweight (2-Shot)',
    description: 'Pass the full mastery exam using at most 2 training examples per concept.',
    max_k_shots: 2,
    gates: SHARED_MASTERY_GATES,
  },
  {
    id: 'middleweight',
    name: 'Middleweight (5-Shot)',
    description: 'Pass the full mastery exam using at most 5 training examples per concept.',
    max_k_shots: 5,
    gates: SHARED_MASTERY_GATES,
  },
  {
    id: 'heavyweight',
    name: 'Heavyweight (10-Shot)',
    description: 'Pass the full mastery exam using at most 10 training examples per concept.',
    max_k_shots: 10,
    gates: SHARED_MASTERY_GATES,
  },
];

export function formatPercent(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

export function formatContenderLabel(modelName: string, methodName: string): string {
  const modelMap: Record<string, string> = {
    baseline_cnn: 'Baseline CNN',
    unified_proto: 'Unified Prototype',
  };
  const methodMap: Record<string, string> = {
    standard_ce: 'Standard CE',
    aug_wd: 'Aug + Weight Decay',
    supcon_focus: 'SupCon + Focus',
  };
  const m = modelMap[modelName] ?? modelName;
  const r = methodMap[methodName] ?? methodName;
  return `${m} · ${r}`;
}

export function compositeGeneralizationScore(row: ContenderReport): number {
  return 0.35 * row.tier1_macro + 0.25 * row.tier2_abstention_acc + 0.4 * row.tier3_macro;
}

export function contendersAtKShot(run: RunSummary, kShots: number): ContenderReport[] {
  return run.contenders
    .filter((c) => c.k_shots === kShots)
    .slice()
    .sort((a, b) => compositeGeneralizationScore(b) - compositeGeneralizationScore(a));
}

export function extractHeatmaps(
  run: RunSummary,
  options: {
    contenderFilter?: string;
    taskFilter?: string;
    sortBy?: 'worst_focus' | 'best_focus' | 'errors_first';
  } = {},
): HeatmapRecord[] {
  const { contenderFilter = 'all', taskFilter = 'all', sortBy = 'worst_focus' } = options;
  const all: HeatmapRecord[] = [];
  for (const c of run.contenders) {
    if (contenderFilter !== 'all' && c.contender_id !== contenderFilter) continue;
    for (const h of c.heatmaps) {
      if (taskFilter !== 'all' && h.task !== taskFilter) continue;
      all.push(h);
    }
  }
  return all.sort((a, b) => {
    if (sortBy === 'best_focus') return b.focus_score - a.focus_score;
    if (sortBy === 'errors_first') {
      if (a.is_correct !== b.is_correct) return a.is_correct ? 1 : -1;
      return a.focus_score - b.focus_score;
    }
    return a.focus_score - b.focus_score;
  });
}

export function buildLearningCurves(run: RunSummary): LearningCurveSeries[] {
  const groups = new Map<string, ContenderReport[]>();
  for (const row of run.contenders) {
    const key = `${row.model_name}__${row.method_name}`;
    const list = groups.get(key) ?? [];
    list.push(row);
    groups.set(key, list);
  }

  const series: LearningCurveSeries[] = [];
  for (const [seriesKey, rows] of groups.entries()) {
    const sorted = rows.slice().sort((a, b) => a.k_shots - b.k_shots);
    const first = sorted[0];
    series.push({
      seriesKey,
      label: formatContenderLabel(first.model_name, first.method_name),
      modelName: first.model_name,
      methodName: first.method_name,
      points: sorted.map((r) => ({
        kShots: r.k_shots,
        clean: r.clean_macro,
        tier1: r.tier1_macro,
        tier2: r.tier2_abstention_acc,
        tier3: r.tier3_macro,
        focus: r.mean_focus_score,
      })),
    });
  }
  return series;
}

export function minShotsToPass(
  series: LearningCurveSeries,
  tier: 'tier1' | 'tier2' | 'tier3',
  threshold = 0.7,
): number | null {
  for (const pt of series.points) {
    if (pt[tier] >= threshold) return pt.kShots;
  }
  return null;
}

export function evaluateContenderInBracket(
  row: ContenderReport,
  bracket: BracketSpec,
): BracketEntry {
  const reasons: string[] = [];
  if (row.k_shots > bracket.max_k_shots) {
    reasons.push(`k_shots=${row.k_shots} exceeds max_k_shots=${bracket.max_k_shots}`);
  }
  if (bracket.max_params != null && row.parameter_count > bracket.max_params) {
    reasons.push(`params=${row.parameter_count} exceeds max_params=${bracket.max_params}`);
  }
  if (bracket.max_epochs != null && row.train_steps > bracket.max_epochs) {
    reasons.push(`train_steps=${row.train_steps} exceeds max_epochs=${bracket.max_epochs}`);
  }

  const eligible = reasons.length === 0;
  const g = bracket.gates;
  const gateResults: BracketGateResult[] = [
    {
      gate_id: 'tier1',
      label: 'Tier 1 Anti-Cheat',
      actual: row.tier1_macro,
      threshold: g.min_tier1,
      comparator: '>=',
      passed: row.tier1_macro >= g.min_tier1,
      margin: Number((row.tier1_macro - g.min_tier1).toFixed(4)),
    },
    {
      gate_id: 'tier2',
      label: 'Tier 2 Novelty',
      actual: row.tier2_abstention_acc,
      threshold: g.min_tier2,
      comparator: '>=',
      passed: row.tier2_abstention_acc >= g.min_tier2,
      margin: Number((row.tier2_abstention_acc - g.min_tier2).toFixed(4)),
    },
    {
      gate_id: 'tier3',
      label: 'Tier 3 Transfer',
      actual: row.tier3_macro,
      threshold: g.min_tier3,
      comparator: '>=',
      passed: row.tier3_macro >= g.min_tier3,
      margin: Number((row.tier3_macro - g.min_tier3).toFixed(4)),
    },
    {
      gate_id: 'focus',
      label: 'Focus Score',
      actual: row.mean_focus_score,
      threshold: g.min_focus,
      comparator: '>=',
      passed: row.mean_focus_score >= g.min_focus,
      margin: Number((row.mean_focus_score - g.min_focus).toFixed(4)),
    },
    {
      gate_id: 'gap',
      label: 'Generalization Gap',
      actual: row.generalization_gap,
      threshold: g.max_gap,
      comparator: '<=',
      passed: row.generalization_gap <= g.max_gap,
      margin: Number((g.max_gap - row.generalization_gap).toFixed(4)),
    },
  ];

  const gatesPassed = gateResults.filter((gr) => gr.passed).length;
  const passedAll = eligible && gatesPassed === gateResults.length;
  const status = !eligible ? 'DISQUALIFIED' : passedAll ? 'PASS' : 'FAIL';

  return {
    contender_id: row.contender_id,
    model_name: row.model_name,
    method_name: row.method_name,
    k_shots: row.k_shots,
    parameter_count: row.parameter_count,
    eligible,
    disqualification_reason: reasons.length > 0 ? reasons.join('; ') : null,
    passed_all_gates: passedAll,
    status,
    gates_passed: gatesPassed,
    gates_total: gateResults.length,
    composite_score: Number(compositeGeneralizationScore(row).toFixed(4)),
    gate_results: gateResults,
  };
}

function compareEntries(a: BracketEntry, b: BracketEntry): number {
  if (a.passed_all_gates !== b.passed_all_gates) return a.passed_all_gates ? -1 : 1;
  if (a.gates_passed !== b.gates_passed) return b.gates_passed - a.gates_passed;
  if (a.composite_score !== b.composite_score) return b.composite_score - a.composite_score;
  return a.k_shots - b.k_shots;
}

export function getBracketStandings(
  run: RunSummary,
  brackets: BracketSpec[] = DEFAULT_BRACKETS,
): BracketStandings[] {
  if (Array.isArray(run.brackets) && run.brackets.length > 0) {
    return run.brackets;
  }

  return brackets.map((bracket) => {
    const bestByFamily = new Map<string, BracketEntry>();
    for (const row of run.contenders) {
      const entry = evaluateContenderInBracket(row, bracket);
      if (!entry.eligible) continue;
      const key = `${entry.model_name}__${entry.method_name}`;
      const existing = bestByFamily.get(key);
      if (!existing || compareEntries(entry, existing) < 0) {
        bestByFamily.set(key, entry);
      }
    }
    const entries = Array.from(bestByFamily.values()).sort(compareEntries);
    const passed = entries.filter((e) => e.passed_all_gates);
    return {
      bracket,
      winner_contender_id: passed[0]?.contender_id ?? null,
      passed_count: passed.length,
      eligible_count: entries.length,
      entries,
    };
  });
}

export function formatGateMargin(gate: BracketGateResult): string {
  const pct = (gate.margin * 100).toFixed(1);
  return gate.margin >= 0 ? `+${pct}%` : `${pct}%`;
}

/**
 * Generalization Probe success rate: percentage of Tier 1 shortcut-trap array probes
 * (Listener + Matching, where a distractor wears the target's old training background)
 * that the model answered correctly. Falls back to (1 - trap_capture_rate) if task
 * breakdowns are absent.
 */
export function generalizationProbeRate(row: ContenderReport): number {
  const listener = row.tier1_by_task?.listener;
  const matching = row.tier1_by_task?.matching;
  if (typeof listener === 'number' && typeof matching === 'number') {
    return Number(((listener + matching) / 2).toFixed(4));
  }
  return Number((1 - row.trap_capture_rate).toFixed(4));
}

export function formatGeneralizationShift(gap: number): string {
  const pct = (Math.abs(gap) * 100).toFixed(1);
  if (gap > 0.0005) return `-${pct}%`;
  if (gap < -0.0005) return `+${pct}%`;
  return '0.0%';
}

export interface TaskPhaseRow {
  taskId: string;
  taskLabel: string;
  clean: number;
  tier1: number;
  drop: number;
  tier2: number;
  focus: number | null;
}

const TASK_LABELS: Array<[string, string]> = [
  ['tact', '1. Tact (Objects)'],
  ['listener', '2. Listener (Animals)'],
  ['mand', '3. Mand (Door & Locks)'],
  ['tracking', '4. Tracking (Shapes)'],
  ['matching', '5. Matching (Vehicles)'],
];

export const TRANSFER_LABELS: Record<string, string> = {
  'tact->matching': 'Tact → Matching (match everyday objects)',
  'tact->listener': 'Tact → Listener (find everyday objects by name)',
  'listener->tact': 'Listener → Tact (name animals from Listener)',
  'any->tracking': 'Any Object → Tracking (track unseen objects/animals)',
  'cross->mand': 'Cross-Task → Mand (use learned color/shape on a door lock)',
};

export function buildModelTaskMatrix(row: ContenderReport): TaskPhaseRow[] {
  const focusByTask = new Map<string, number[]>();
  for (const hm of row.heatmaps) {
    const arr = focusByTask.get(hm.task) ?? [];
    arr.push(hm.focus_score);
    focusByTask.set(hm.task, arr);
  }

  return TASK_LABELS.map(([taskId, taskLabel]) => {
    const clean = row.clean_by_task[taskId] ?? 0;
    const tier1 = row.tier1_by_task[taskId] ?? 0;
    const tier2 = row.tier2_by_task[taskId] ?? 0;
    const hmScores = focusByTask.get(taskId);
    let focus: number | null = null;
    if (hmScores && hmScores.length > 0) {
      focus = hmScores.reduce((acc, v) => acc + v, 0) / hmScores.length;
    } else if (taskId === 'mand') {
      focus = row.mand_lock_focus_score;
    }
    return {
      taskId,
      taskLabel,
      clean,
      tier1,
      drop: Number((clean - tier1).toFixed(4)),
      tier2,
      focus,
    };
  });
}
