import { describe, expect, it } from 'vitest';

import {
  buildLearningCurves,
  buildModelTaskMatrix,
  compositeGeneralizationScore,
  contendersAtKShot,
  DEFAULT_BRACKETS,
  evaluateContenderInBracket,
  extractHeatmaps,
  formatGateMargin,
  formatGeneralizationShift,
  formatPercent,
  generalizationProbeRate,
  getBracketStandings,
  minShotsToPass,
} from './analytics';
import { SAMPLE_RUN_SUMMARY } from './sampleRun';

describe('Generalization Lab analytics', () => {
  it('ranks contenders at a given k-shot slice by composite generalization score', () => {
    const ranked = contendersAtKShot(SAMPLE_RUN_SUMMARY, 10);
    expect(ranked.length).toBe(3);
    expect(ranked[0].model_name).toBe('unified_proto');
    expect(compositeGeneralizationScore(ranked[0])).toBeGreaterThan(compositeGeneralizationScore(ranked[2]));
  });

  it('builds sorted k-shot learning curves and finds minimum shots to pass threshold', () => {
    const curves = buildLearningCurves(SAMPLE_RUN_SUMMARY);
    const unified = curves.find((c) => c.modelName === 'unified_proto');
    const baseline = curves.find((c) => c.seriesKey === 'baseline_cnn__standard_ce');

    expect(unified).toBeDefined();
    expect(baseline).toBeDefined();
    expect(minShotsToPass(unified!, 'tier1', 0.7)).toBe(1);
    expect(minShotsToPass(unified!, 'tier3', 0.75)).toBe(10);
    expect(minShotsToPass(baseline!, 'tier3', 0.5)).toBeNull();
  });

  it('sorts cheating heatmaps by worst focus score first', () => {
    const runWithHeatmaps = {
      ...SAMPLE_RUN_SUMMARY,
      contenders: [
        {
          ...SAMPLE_RUN_SUMMARY.contenders[1],
          heatmaps: [
            {
              sample_id: 'high_focus',
              contender_id: 'baseline_cnn__standard_ce__k10',
              task: 'mand',
              tier: 'tier1',
              concept_id: 'silver_lock',
              confounder_name: 'door_white',
              predicted_label: 'silver_key',
              ground_truth_label: 'silver_key',
              is_correct: true,
              focus_score: 0.78,
              target_area_ratio: 0.08,
              image_rel_path: 'runs/x/a.png',
            },
            {
              sample_id: 'door_cheat',
              contender_id: 'baseline_cnn__standard_ce__k10',
              task: 'mand',
              tier: 'tier1',
              concept_id: 'silver_lock',
              confounder_name: 'door_white',
              predicted_label: 'gold_key',
              ground_truth_label: 'silver_key',
              is_correct: false,
              focus_score: 0.07,
              target_area_ratio: 0.08,
              image_rel_path: 'runs/x/b.png',
            },
          ],
        },
      ],
    };
    const worst = extractHeatmaps(runWithHeatmaps, { sortBy: 'worst_focus' });
    expect(worst[0].sample_id).toBe('door_cheat');
    expect(formatPercent(worst[0].focus_score)).toBe('7.0%');
  });

  it('enforces bracket k-shot caps and pass/fail gates across weight classes', () => {
    const standings = getBracketStandings(SAMPLE_RUN_SUMMARY);
    expect(standings.length).toBe(4);

    const flyweight = standings.find((s) => s.bracket.id === 'flyweight')!;
    expect(flyweight.winner_contender_id).toBe('unified_proto__supcon_focus__k1');
    expect(flyweight.passed_count).toBe(1);

    const k10Row = SAMPLE_RUN_SUMMARY.contenders.find(
      (c) => c.contender_id === 'unified_proto__supcon_focus__k10',
    )!;
    const disqualified = evaluateContenderInBracket(k10Row, DEFAULT_BRACKETS[0]);
    expect(disqualified.eligible).toBe(false);
    expect(disqualified.status).toBe('DISQUALIFIED');

    const heavyweight = standings.find((s) => s.bracket.id === 'heavyweight')!;
    expect(heavyweight.winner_contender_id).toBe('unified_proto__supcon_focus__k10');
    const firstGate = heavyweight.entries[0].gate_results[0];
    expect(formatGateMargin(firstGate)).toMatch(/^\+/);
  });

  it('builds a complete 5-task phase matrix for any single contender', () => {
    const k10Row = SAMPLE_RUN_SUMMARY.contenders.find(
      (c) => c.contender_id === 'unified_proto__supcon_focus__k10',
    )!;
    const matrix = buildModelTaskMatrix(k10Row);
    expect(matrix.length).toBe(5);
    expect(matrix[0].taskId).toBe('tact');
    expect(matrix[2].taskId).toBe('mand');
    expect(matrix[2].focus).toBe(k10Row.mand_lock_focus_score);
    expect(matrix[0].drop).toBeCloseTo(matrix[0].clean - matrix[0].tier1, 4);
    expect(generalizationProbeRate(k10Row)).toBeCloseTo(0.89, 4);
    expect(formatGeneralizationShift(k10Row.generalization_gap)).toBe('-6.0%');
  });
});
