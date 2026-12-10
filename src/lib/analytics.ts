import type { ContenderReport, HeatmapRecord, LearningCurveSeries, RunSummary } from './types';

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
