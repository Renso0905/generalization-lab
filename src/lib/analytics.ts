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
  min_tier1: 0.8,
  tier1_scope: 'per_task' as const,
  min_tier2: 0.8,
  tier2_scope: 'per_task' as const,
  min_tier3: 0.65,
  min_focus: 0.2,
  max_gap: 0.3,
};

export const DEFAULT_BRACKETS: BracketSpec[] = [
  {
    id: 'lightweight',
    name: 'Lightweight',
    description:
      'Pass the full mastery exam (every task >= 80% on Tier 1 and Tier 2) using at most 2 examples per concept and 15 training epochs.',
    max_k_shots: 2,
    max_epochs: 15,
    gates: SHARED_MASTERY_GATES,
  },
  {
    id: 'middleweight',
    name: 'Middleweight',
    description:
      'Pass the full mastery exam (every task >= 80% on Tier 1 and Tier 2) using at most 5 examples per concept and 35 training epochs.',
    max_k_shots: 5,
    max_epochs: 35,
    gates: SHARED_MASTERY_GATES,
  },
  {
    id: 'heavyweight',
    name: 'Heavyweight',
    description:
      'Pass the full mastery exam (every task >= 80% on Tier 1 and Tier 2) using at most 10 examples per concept and 70 training epochs.',
    max_k_shots: 10,
    max_epochs: 70,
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

export function contenderEpochs(row: ContenderReport): number {
  return typeof row.epochs === 'number' && row.epochs > 0 ? row.epochs : row.train_steps;
}

export function weakestTaskScore(
  byTask: Record<string, number> | undefined,
): { task: string; value: number } | null {
  const entries = Object.entries(byTask ?? {});
  if (entries.length === 0) return null;
  entries.sort((a, b) => (a[1] !== b[1] ? a[1] - b[1] : a[0].localeCompare(b[0])));
  return { task: entries[0][0], value: entries[0][1] };
}

export function getEpochCheckpoints(run: RunSummary): number[] {
  if (Array.isArray(run.epoch_checkpoints) && run.epoch_checkpoints.length > 0) {
    return run.epoch_checkpoints.slice().sort((a, b) => a - b);
  }
  const uniq = Array.from(new Set(run.contenders.map((c) => contenderEpochs(c))));
  return uniq.sort((a, b) => a - b);
}

export function contendersAtSlice(
  run: RunSummary,
  kShots: number,
  epochs?: number,
): ContenderReport[] {
  const targetEpochs = epochs ?? Math.max(...getEpochCheckpoints(run));
  const exact = run.contenders.filter(
    (c) => c.k_shots === kShots && contenderEpochs(c) === targetEpochs,
  );
  const rows = exact.length > 0 ? exact : run.contenders.filter((c) => c.k_shots === kShots);
  return rows
    .slice()
    .sort((a, b) => compositeGeneralizationScore(b) - compositeGeneralizationScore(a));
}

export function contendersAtKShot(run: RunSummary, kShots: number): ContenderReport[] {
  return contendersAtSlice(run, kShots);
}

export function extractHeatmaps(
  run: RunSummary,
  options: {
    contenderFilter?: string;
    taskFilter?: string;
    sortBy?: 'worst_focus' | 'best_focus' | 'errors_first';
    onlyWithImages?: boolean;
  } = {},
): HeatmapRecord[] {
  const {
    contenderFilter = 'all',
    taskFilter = 'all',
    sortBy = 'worst_focus',
    onlyWithImages = true,
  } = options;
  const all: HeatmapRecord[] = [];
  for (const c of run.contenders) {
    if (contenderFilter !== 'all' && c.contender_id !== contenderFilter) continue;
    for (const h of c.heatmaps) {
      if (onlyWithImages && (!h.image_rel_path || h.image_rel_path.trim().length === 0)) continue;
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
  const maxEp = Math.max(...getEpochCheckpoints(run));
  const groups = new Map<string, ContenderReport[]>();
  for (const row of run.contenders) {
    // Use the highest epoch checkpoint per k so learning curves show data-scaling cleanly
    if (contenderEpochs(row) !== maxEp) continue;
    const key = `${row.model_name}__${row.method_name}`;
    const list = groups.get(key) ?? [];
    list.push(row);
    groups.set(key, list);
  }
  if (groups.size === 0) {
    for (const row of run.contenders) {
      const key = `${row.model_name}__${row.method_name}`;
      const list = groups.get(key) ?? [];
      list.push(row);
      groups.set(key, list);
    }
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

function evaluateTierGate(
  gateId: 'tier1' | 'tier2',
  labelBase: string,
  byTask: Record<string, number> | undefined,
  macroValue: number,
  threshold: number,
  scope: string = 'per_task',
): BracketGateResult {
  if (scope === 'per_task') {
    const entries = Object.entries(byTask ?? {});
    if (entries.length === 0) {
      return {
        gate_id: gateId,
        label: `${labelBase} (Every Task)`,
        actual: 0,
        threshold,
        comparator: '>=',
        passed: false,
        margin: Number((0 - threshold).toFixed(4)),
        detail: 'No per-task scores available',
        tasks_passed: 0,
        tasks_total: 0,
      };
    }
    entries.sort((a, b) => (a[1] !== b[1] ? a[1] - b[1] : a[0].localeCompare(b[0])));
    const [weakestTask, weakestVal] = entries[0];
    const tasksPassed = entries.filter(([, v]) => v >= threshold).length;
    const tasksTotal = entries.length;
    return {
      gate_id: gateId,
      label: `${labelBase} (Every Task)`,
      actual: Number(weakestVal.toFixed(4)),
      threshold,
      comparator: '>=',
      passed: weakestVal >= threshold,
      margin: Number((weakestVal - threshold).toFixed(4)),
      detail: `${tasksPassed}/${tasksTotal} tasks >= ${Math.round(threshold * 100)}% (weakest: ${weakestTask} ${(weakestVal * 100).toFixed(1)}%)`,
      tasks_passed: tasksPassed,
      tasks_total: tasksTotal,
    };
  }

  return {
    gate_id: gateId,
    label: labelBase,
    actual: macroValue,
    threshold,
    comparator: '>=',
    passed: macroValue >= threshold,
    margin: Number((macroValue - threshold).toFixed(4)),
  };
}

export function evaluateContenderInBracket(
  row: ContenderReport,
  bracket: BracketSpec,
): BracketEntry {
  const reasons: string[] = [];
  const rowEpochs = contenderEpochs(row);
  if (row.k_shots > bracket.max_k_shots) {
    reasons.push(`k_shots=${row.k_shots} exceeds max_k_shots=${bracket.max_k_shots}`);
  }
  if (bracket.max_params != null && row.parameter_count > bracket.max_params) {
    reasons.push(`params=${row.parameter_count} exceeds max_params=${bracket.max_params}`);
  }
  if (bracket.max_epochs != null && rowEpochs > bracket.max_epochs) {
    reasons.push(`epochs=${rowEpochs} exceeds max_epochs=${bracket.max_epochs}`);
  }

  const eligible = reasons.length === 0;
  const g = bracket.gates;
  const gateResults: BracketGateResult[] = [
    evaluateTierGate(
      'tier1',
      'Tier 1 Anti-Cheat',
      row.tier1_by_task,
      row.tier1_macro,
      g.min_tier1,
      g.tier1_scope ?? 'per_task',
    ),
    evaluateTierGate(
      'tier2',
      'Tier 2 Novelty',
      row.tier2_by_task,
      row.tier2_abstention_acc,
      g.min_tier2,
      g.tier2_scope ?? 'per_task',
    ),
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
      label: 'Generalization Drop',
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
    epochs: rowEpochs,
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
 * Generalization Probe success rate: percentage of Tier 1 shortcut-trap 3-choice array probes
 * (Listener, Matching, plus Mutual & Combinatorial when present) that the model answered correctly.
 * Returns null if either core probe task (listener or matching) is missing—never infers success
 * from (1 - trap_capture_rate), since a model can score 0% while avoiding the trap distractor.
 */
export function generalizationProbeRate(row: ContenderReport): number | null {
  const listener = row.tier1_by_task?.listener;
  const matching = row.tier1_by_task?.matching;
  if (typeof listener !== 'number' || typeof matching !== 'number') {
    return null;
  }
  const vals = [listener, matching];
  for (const key of ['mutual', 'combinatorial'] as const) {
    const v = row.tier1_by_task?.[key];
    if (typeof v === 'number') vals.push(v);
  }
  const mean = vals.reduce((acc, v) => acc + v, 0) / vals.length;
  return Number(mean.toFixed(4));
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
  group: 'perceptual' | 'relational';
  clean: number;
  tier1: number;
  drop: number;
  tier2: number;
  focus: number | null;
}

const TASK_DEFS: Array<[string, string, 'perceptual' | 'relational']> = [
  ['tact', '1. Tact (Objects)', 'perceptual'],
  ['listener', '2. Listener (Animals)', 'perceptual'],
  ['mand', '3. Mand (Door & Locks)', 'perceptual'],
  ['tracking', '4. Tracking (Shapes)', 'perceptual'],
  ['matching', '5. Matching (Vehicles)', 'perceptual'],
  ['mutual', '6. Mutual Entailment (Letters)', 'relational'],
  ['combinatorial', '7. Combinatorial Entailment (Numbers)', 'relational'],
];

export const TRANSFER_LABELS: Record<string, string> = {
  'tact->matching': 'Tact → Matching (match everyday objects)',
  'tact->listener': 'Tact → Listener (find everyday objects by name)',
  'listener->tact': 'Listener → Tact (name animals from Listener)',
  'any->tracking': 'Any Object → Tracking (track unseen objects/animals)',
  'cross->mand': 'Cross-Task → Mand (use learned color/shape on a door lock)',
  'numbers->mutual': 'Numbers → Mutual (reverse 1-hop on Combinatorial numbers)',
  'letters->matching': 'Letters → Matching (match unseen letter cards)',
};

export function buildModelTaskMatrix(row: ContenderReport): TaskPhaseRow[] {
  const focusByTask = new Map<string, number[]>();
  for (const hm of row.heatmaps) {
    const arr = focusByTask.get(hm.task) ?? [];
    arr.push(hm.focus_score);
    focusByTask.set(hm.task, arr);
  }

  return TASK_DEFS.filter(([taskId]) => taskId in row.clean_by_task || taskId in row.tier1_by_task).map(
    ([taskId, taskLabel, group]) => {
      const clean = row.clean_by_task[taskId] ?? 0;
      const tier1 = row.tier1_by_task[taskId] ?? 0;
      const tier2 = row.tier2_by_task[taskId] ?? 0;
      const hmScores = focusByTask.get(taskId);
      let focus: number | null = null;
      if (typeof row.focus_by_task?.[taskId] === 'number') {
        focus = row.focus_by_task[taskId];
      } else if (hmScores && hmScores.length > 0) {
        focus = hmScores.reduce((acc, v) => acc + v, 0) / hmScores.length;
      } else if (taskId === 'mand') {
        focus = row.mand_lock_focus_score;
      }
      return {
        taskId,
        taskLabel,
        group,
        clean,
        tier1,
        drop: Number((clean - tier1).toFixed(4)),
        tier2,
        focus,
      };
    },
  );
}

export interface ModelGridData {
  kValues: number[];
  epochValues: number[];
  cells: Record<string, ContenderReport>; // key `${k}__${epochs}`
  deltaFromData: number; // average Tier 1 gain going from min k -> max k
  deltaFromEpochs: number; // average Tier 1 gain going from min epoch -> max epoch
  bottleneckDiagnosis: string;
}

export function buildModelGrid(
  run: RunSummary,
  modelName: string,
  methodName: string,
): ModelGridData {
  const matching = run.contenders.filter(
    (c) => c.model_name === modelName && c.method_name === methodName,
  );
  const kValues = Array.from(new Set(matching.map((c) => c.k_shots))).sort((a, b) => a - b);
  const epochValues = Array.from(new Set(matching.map((c) => contenderEpochs(c)))).sort(
    (a, b) => a - b,
  );
  const cells: Record<string, ContenderReport> = {};
  for (const row of matching) {
    cells[`${row.k_shots}__${contenderEpochs(row)}`] = row;
  }

  const dataDeltas: number[] = [];
  if (kValues.length >= 2) {
    const kMin = kValues[0];
    const kMax = kValues[kValues.length - 1];
    for (const ep of epochValues) {
      const lo = cells[`${kMin}__${ep}`];
      const hi = cells[`${kMax}__${ep}`];
      if (lo && hi) dataDeltas.push(hi.tier1_macro - lo.tier1_macro);
    }
  }

  const epochDeltas: number[] = [];
  if (epochValues.length >= 2) {
    const eMin = epochValues[0];
    const eMax = epochValues[epochValues.length - 1];
    for (const k of kValues) {
      const lo = cells[`${k}__${eMin}`];
      const hi = cells[`${k}__${eMax}`];
      if (lo && hi) epochDeltas.push(hi.tier1_macro - lo.tier1_macro);
    }
  }

  const deltaFromData =
    dataDeltas.length > 0 ? dataDeltas.reduce((a, b) => a + b, 0) / dataDeltas.length : 0;
  const deltaFromEpochs =
    epochDeltas.length > 0 ? epochDeltas.reduce((a, b) => a + b, 0) / epochDeltas.length : 0;

  let bottleneckDiagnosis = 'Single checkpoint (run with multiple k & epochs to diagnose scaling).';
  if (kValues.length >= 2 || epochValues.length >= 2) {
    if (deltaFromEpochs < -0.04) {
      bottleneckDiagnosis =
        'Overfitting with extra epochs: more study passes hurt Tier 1 accuracy (shortcut memorization).';
    } else if (deltaFromData > deltaFromEpochs + 0.05) {
      bottleneckDiagnosis =
        'Data-limited (k): adding examples helps much more than adding training epochs.';
    } else if (deltaFromEpochs > deltaFromData + 0.05) {
      bottleneckDiagnosis =
        'Practice-limited (epochs): extra training passes help more than adding more examples.';
    } else if (deltaFromData > 0.03 && deltaFromEpochs > 0.03) {
      bottleneckDiagnosis = 'Balanced scaling: improves with both more examples (k) and more epochs.';
    } else {
      bottleneckDiagnosis =
        'Architecture-limited: neither more examples nor more epochs substantially raises Tier 1.';
    }
  }

  return {
    kValues,
    epochValues,
    cells,
    deltaFromData: Number(deltaFromData.toFixed(4)),
    deltaFromEpochs: Number(deltaFromEpochs.toFixed(4)),
    bottleneckDiagnosis,
  };
}
