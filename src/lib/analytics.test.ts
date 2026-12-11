import { describe, expect, it } from 'vitest';

import {
  buildLearningCurves,
  buildModelGrid,
  buildModelTaskMatrix,
  compositeGeneralizationScore,
  contenderEpochs,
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
  weakestTaskScore,
} from './analytics';
import { SAMPLE_RUN_SUMMARY } from './sampleRun';
import type { RunSummary } from './types';

describe('Generalization Lab analytics', () => {
  it('ranks contenders at a given k-shot slice by composite generalization score', () => {
    const ranked = contendersAtKShot(SAMPLE_RUN_SUMMARY, 10);
    expect(ranked.length).toBe(3);
    expect(ranked[0].model_name).toBe('unified_proto');
    expect(compositeGeneralizationScore(ranked[0])).toBeGreaterThan(
      compositeGeneralizationScore(ranked[2]),
    );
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

  it('enforces dual-cap (k-shot + epoch) limits and per-task 80% Tier 1 & Tier 2 gates across 3 weight classes', () => {
    const standings = getBracketStandings(SAMPLE_RUN_SUMMARY);
    expect(standings.map((s) => s.bracket.id)).toEqual(['lightweight', 'middleweight', 'heavyweight']);

    const k1Row = SAMPLE_RUN_SUMMARY.contenders.find(
      (c) => c.contender_id === 'unified_proto__supcon_focus__k1',
    )!;
    // k1Row has train_steps=35, which exceeds Lightweight's max_epochs=15!
    const disqByEpoch = evaluateContenderInBracket(k1Row, DEFAULT_BRACKETS[0]);
    expect(disqByEpoch.eligible).toBe(false);
    expect(disqByEpoch.status).toBe('DISQUALIFIED');

    // k1Row has tasks in 68%–78% range, so under per-task >= 80% Middleweight stays unclaimed
    const middleweight = standings.find((s) => s.bracket.id === 'middleweight')!;
    expect(middleweight.winner_contender_id).toBeNull();

    // k10Row clears >= 80% on every task in Tier 1 & Tier 2, plus Tier 3 >= 65%
    const heavyweight = standings.find((s) => s.bracket.id === 'heavyweight')!;
    expect(heavyweight.winner_contender_id).toBe('unified_proto__supcon_focus__k10');
    const firstGate = heavyweight.entries[0].gate_results[0];
    expect(firstGate.tasks_passed).toBe(5);
    expect(firstGate.tasks_total).toBe(5);
    expect(formatGateMargin(firstGate)).toMatch(/^\+/);

    // One weak task must fail the per-task Tier 1 gate even if tier1_macro >= 85%
    const k10Row = SAMPLE_RUN_SUMMARY.contenders.find(
      (c) => c.contender_id === 'unified_proto__supcon_focus__k10',
    )!;
    const skewed = {
      ...k10Row,
      tier1_macro: 0.88,
      tier1_by_task: { ...k10Row.tier1_by_task, tact: 0.4 },
    };
    const skewedVerdict = evaluateContenderInBracket(skewed, DEFAULT_BRACKETS[2]);
    expect(skewedVerdict.status).toBe('FAIL');
    expect(skewedVerdict.gate_results[0].passed).toBe(false);
    expect(skewedVerdict.gate_results[0].actual).toBeCloseTo(0.4, 4);
    expect(skewedVerdict.gate_results[0].tasks_passed).toBe(4);
  });

  it('builds a 2D (k x epochs) diagnostic grid and identifies data-limited scaling', () => {
    const base = SAMPLE_RUN_SUMMARY.contenders[5];
    const gridRun: RunSummary = {
      ...SAMPLE_RUN_SUMMARY,
      k_shots: [2, 10],
      epoch_checkpoints: [15, 70],
      contenders: [
        { ...base, contender_id: 'u__k2__e15', k_shots: 2, train_steps: 15, tier1_macro: 0.45 },
        { ...base, contender_id: 'u__k2__e70', k_shots: 2, train_steps: 70, tier1_macro: 0.48 },
        { ...base, contender_id: 'u__k10__e15', k_shots: 10, train_steps: 15, tier1_macro: 0.72 },
        { ...base, contender_id: 'u__k10__e70', k_shots: 10, train_steps: 70, tier1_macro: 0.76 },
      ],
    };

    const grid = buildModelGrid(gridRun, base.model_name, base.method_name);
    expect(grid.kValues).toEqual([2, 10]);
    expect(grid.epochValues).toEqual([15, 70]);
    expect(grid.deltaFromData).toBeGreaterThan(0.2);
    expect(grid.bottleneckDiagnosis).toMatch(/Data-limited/i);

    const matrix = buildModelTaskMatrix(base);
    expect(matrix.length).toBe(5);
    expect(generalizationProbeRate(base)).toBeCloseTo(0.89, 4);
    expect(formatGeneralizationShift(base.generalization_gap)).toBe('-6.0%');
  });

  it('returns null (Not available) for Generalization Probe when listener or matching is missing, even if trap_capture_rate is 0', () => {
    const allWrongMissingMatching = {
      ...SAMPLE_RUN_SUMMARY.contenders[0],
      trap_capture_rate: 0.0, // got every probe wrong by picking the non-trap distractor
      tier1_by_task: { tact: 0, listener: 0, mand: 0, tracking: 0 },
    };
    const allWrongMissingBoth = {
      ...SAMPLE_RUN_SUMMARY.contenders[0],
      trap_capture_rate: 0.0,
      tier1_by_task: {},
    };
    expect(generalizationProbeRate(allWrongMissingMatching)).toBeNull();
    expect(generalizationProbeRate(allWrongMissingBoth)).toBeNull();
  });

  it('filters imageless heatmaps by default, prefers focus_by_task, and separates epochs from mini-batch train_steps', () => {
    const base = SAMPLE_RUN_SUMMARY.contenders[5];
    const minibatch = {
      ...base,
      contender_id: 'phase2__k2__e15',
      k_shots: 2,
      epochs: 15,
      train_steps: 180,
      focus_by_task: { tact: 0.62, mand: 0.51 },
      heatmaps: [
        {
          sample_id: 'no_img',
          contender_id: 'phase2__k2__e15',
          task: 'tact',
          tier: 'tier1',
          concept_id: 'fork',
          confounder_name: 'wood_table',
          predicted_label: 'fork',
          ground_truth_label: 'fork',
          is_correct: true,
          focus_score: 0.05,
          target_area_ratio: 0.1,
          image_rel_path: '',
        },
        {
          sample_id: 'has_img',
          contender_id: 'phase2__k2__e15',
          task: 'tact',
          tier: 'tier1',
          concept_id: 'cup',
          confounder_name: 'wood_table',
          predicted_label: 'cup',
          ground_truth_label: 'cup',
          is_correct: true,
          focus_score: 0.42,
          target_area_ratio: 0.1,
          image_rel_path: 'runs/x/tact_0.png',
        },
      ],
    };
    expect(contenderEpochs(minibatch)).toBe(15);
    const lw = evaluateContenderInBracket(minibatch, DEFAULT_BRACKETS[0]);
    expect(lw.eligible).toBe(true);
    expect(lw.status).toBe('PASS');

    const visible = extractHeatmaps({ ...SAMPLE_RUN_SUMMARY, contenders: [minibatch] });
    expect(visible.map((h) => h.sample_id)).toEqual(['has_img']);

    const matrix = buildModelTaskMatrix(minibatch);
    const tactRow = matrix.find((r) => r.taskId === 'tact')!;
    expect(tactRow.focus).toBeCloseTo(0.62, 4);
    expect(weakestTaskScore({ tact: 0.9, mand: 0.45, listener: 0.8 })).toEqual({
      task: 'mand',
      value: 0.45,
    });
  });
});
