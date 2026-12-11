import { useState } from 'react';

import {
  buildModelGrid,
  buildModelTaskMatrix,
  contenderEpochs,
  formatContenderLabel,
  formatGeneralizationShift,
  formatPercent,
  generalizationProbeRate,
  TRANSFER_LABELS,
} from '../lib/analytics';
import type { ContenderReport, RunSummary } from '../lib/types';

interface ModelReportCardProps {
  run: RunSummary;
  model: ContenderReport;
  onSelectCheckpoint: (contenderId: string) => void;
}

type GridMetric = 'tier1' | 'probe' | 'tier2' | 'tier3' | 'focus';

function dropBadgeClass(drop: number): string {
  if (drop >= 0.35) return 'high-cheat';
  if (drop >= 0.15) return 'moderate';
  return 'clean';
}

function barTone(value: number): string {
  if (value >= 0.65) return '';
  if (value >= 0.4) return 'warn';
  return 'danger';
}

function masteryBadgeClass(score: number): string {
  if (score >= 0.8) return 'clean';
  if (score >= 0.5) return 'moderate';
  return 'high-cheat';
}

function metricValueForCell(cell: ContenderReport, metric: GridMetric): number | null {
  if (metric === 'probe') return generalizationProbeRate(cell);
  if (metric === 'tier2') return cell.tier2_abstention_acc;
  if (metric === 'tier3') return cell.tier3_macro;
  if (metric === 'focus') return cell.mean_focus_score;
  return cell.tier1_macro;
}

function gridCellTone(metric: GridMetric, val: number | null): string {
  if (val === null) return '';
  if (metric === 'focus') {
    if (val >= 0.2) return 'strong';
    if (val < 0.1) return 'weak';
    return '';
  }
  if (metric === 'tier3') {
    if (val >= 0.65) return 'strong';
    if (val < 0.35) return 'weak';
    return '';
  }
  if (val >= 0.8) return 'strong';
  if (val < 0.5) return 'weak';
  return '';
}

export function ModelReportCard({
  run,
  model,
  onSelectCheckpoint,
}: ModelReportCardProps) {
  const [gridMetric, setGridMetric] = useState<GridMetric>('tier1');
  const rows = buildModelTaskMatrix(model);
  const perceptualRows = rows.filter((r) => r.group === 'perceptual');
  const relationalRows = rows.filter((r) => r.group === 'relational');
  const transferEntries = Object.entries(model.tier3_by_transfer);
  const probeRate = generalizationProbeRate(model);
  const grid = buildModelGrid(run, model.model_name, model.method_name);
  const hasMultiCellGrid = grid.kValues.length > 1 || grid.epochValues.length > 1;

  return (
    <section className="report-card" aria-label="Selected Model Report Card">
      <div className="report-card-header">
        <div>
          <span className="hero-stat-label">Selected Model Report Card</span>
          <h2 className="section-heading bracket-title">
            {formatContenderLabel(model.model_name, model.method_name)} (k={model.k_shots},{' '}
            {contenderEpochs(model)} epochs)
          </h2>
          <p className="section-note">
            Click any cell in the Examples (k) × Epochs grid below to inspect how this model
            performed under different data and training budgets.
          </p>
        </div>
      </div>

      {hasMultiCellGrid && (
        <div className="grid-panel">
          <div className="grid-panel-head">
            <div>
              <h3 className="sub-heading grid-heading">
                Examples (k) × Practice (Epochs) Matrix
              </h3>
              <p className="section-note grid-diagnosis">
                <strong>Diagnosis:</strong> {grid.bottleneckDiagnosis} (Data shift:{' '}
                {grid.deltaFromData >= 0 ? '+' : ''}
                {(grid.deltaFromData * 100).toFixed(1)}% · Epoch shift:{' '}
                {grid.deltaFromEpochs >= 0 ? '+' : ''}
                {(grid.deltaFromEpochs * 100).toFixed(1)}%)
              </p>
            </div>
            <div className="shot-switcher" role="group" aria-label="Grid metric">
              {(
                [
                  ['tier1', 'Tier 1'],
                  ['probe', 'Gen. Probe'],
                  ['tier2', 'Tier 2'],
                  ['tier3', 'Tier 3'],
                  ['focus', 'Focus'],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  className={`shot-pill ${gridMetric === key ? 'active' : ''}`}
                  onClick={() => setGridMetric(key)}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="table-wrap">
            <table className="lab-table grid-table">
              <thead>
                <tr>
                  <th>Examples (k) \ Epochs</th>
                  {grid.epochValues.map((ep) => (
                    <th className="num" key={ep}>
                      {ep} epochs
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {grid.kValues.map((k) => (
                  <tr key={k}>
                    <td>
                      <strong>k = {k}</strong>
                    </td>
                    {grid.epochValues.map((ep) => {
                      const cell = grid.cells[`${k}__${ep}`];
                      if (!cell) {
                        return (
                          <td className="num" key={ep}>
                            —
                          </td>
                        );
                      }
                      const isActive = cell.contender_id === model.contender_id;
                      const val = metricValueForCell(cell, gridMetric);
                      return (
                        <td className="num" key={ep}>
                          <button
                            type="button"
                            className={`grid-cell-btn ${isActive ? 'active' : ''} ${gridCellTone(gridMetric, val)}`}
                            onClick={() => onSelectCheckpoint(cell.contender_id)}
                            aria-pressed={isActive}
                          >
                            {val !== null ? formatPercent(val) : 'N/A'}
                          </button>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <dl className="spec-strip">
        <div className="spec-item">
          <dt>Parameters</dt>
          <dd>{model.parameter_count.toLocaleString()}</dd>
        </div>
        <div className="spec-item">
          <dt>Training Budget</dt>
          <dd>
            k={model.k_shots} · {contenderEpochs(model)} epochs
            {model.train_steps !== contenderEpochs(model) ? ` (${model.train_steps} steps)` : ''}
          </dd>
        </div>
        <div className="spec-item">
          <dt>Train Time</dt>
          <dd>{model.train_time_sec.toFixed(2)} s</dd>
        </div>
        <div className="spec-item">
          <dt>Inference Speed</dt>
          <dd>{model.inference_ms_per_sample.toFixed(2)} ms / img</dd>
        </div>
        <div className="spec-item">
          <dt>Generalization Drop</dt>
          <dd>{formatGeneralizationShift(model.generalization_gap)}</dd>
        </div>
        <div className="spec-item">
          <dt>Generalization Probe</dt>
          <dd>{probeRate !== null ? formatPercent(probeRate) : 'Not available'}</dd>
        </div>
        <div className="spec-item">
          <dt>Tier 2 OOD AUROC</dt>
          <dd>{model.tier2_ood_auroc.toFixed(2)}</dd>
        </div>
      </dl>

      <h3 className="sub-heading">Performance by Task Across All Phases</h3>
      <div className="table-wrap">
        <table className="lab-table">
          <thead>
            <tr>
              <th>Task</th>
              <th className="num">Baseline (Clean)</th>
              <th className="num">Generalization Drop</th>
              <th className="num">Tier 1 (Anti-Cheat)</th>
              <th className="num">Tier 2 (&ldquo;I Don&rsquo;t Know&rdquo;)</th>
              <th className="num">Focus Score</th>
            </tr>
          </thead>
          <tbody>
            <tr className="group-divider-row">
              <td colSpan={6}>Perceptual Tasks (1–5)</td>
            </tr>
            {perceptualRows.map((r) => (
              <tr key={r.taskId}>
                <td>{r.taskLabel}</td>
                <td className="num">{formatPercent(r.clean)}</td>
                <td className="num">
                  <span className={`gap-badge ${dropBadgeClass(r.drop)}`}>
                    {formatGeneralizationShift(r.drop)}
                  </span>
                </td>
                <td className="num">
                  <span className={`gap-badge ${masteryBadgeClass(r.tier1)}`}>
                    {formatPercent(r.tier1)}
                  </span>
                </td>
                <td className="num">
                  <span className={`gap-badge ${masteryBadgeClass(r.tier2)}`}>
                    {formatPercent(r.tier2)}
                  </span>
                </td>
                <td className="num">{r.focus !== null ? formatPercent(r.focus) : '—'}</td>
              </tr>
            ))}

            {relationalRows.length > 0 && (
              <>
                <tr className="group-divider-row">
                  <td colSpan={6}>Relational Entailment Tasks (6–7 · RFT)</td>
                </tr>
                {relationalRows.map((r) => (
                  <tr key={r.taskId}>
                    <td>{r.taskLabel}</td>
                    <td className="num">{formatPercent(r.clean)}</td>
                    <td className="num">
                      <span className={`gap-badge ${dropBadgeClass(r.drop)}`}>
                        {formatGeneralizationShift(r.drop)}
                      </span>
                    </td>
                    <td className="num">
                      <span className={`gap-badge ${masteryBadgeClass(r.tier1)}`}>
                        {formatPercent(r.tier1)}
                      </span>
                    </td>
                    <td className="num">
                      <span className={`gap-badge ${masteryBadgeClass(r.tier2)}`}>
                        {formatPercent(r.tier2)}
                      </span>
                    </td>
                    <td className="num">{r.focus !== null ? formatPercent(r.focus) : '—'}</td>
                  </tr>
                ))}
              </>
            )}
          </tbody>
          <tfoot>
            <tr className="summary-row">
              <td>Overall Average</td>
              <td className="num">{formatPercent(model.clean_macro)}</td>
              <td className="num">
                <span className={`gap-badge ${dropBadgeClass(model.generalization_gap)}`}>
                  {formatGeneralizationShift(model.generalization_gap)}
                </span>
              </td>
              <td className="num">{formatPercent(model.tier1_macro)}</td>
              <td className="num">{formatPercent(model.tier2_abstention_acc)}</td>
              <td className="num">{formatPercent(model.mean_focus_score)}</td>
            </tr>
          </tfoot>
        </table>
      </div>

      <h3 className="sub-heading">
        Tier 3 Cross-Task Transfer (Zero-Shot — Overall {formatPercent(model.tier3_macro)})
      </h3>
      <div className="transfer-list">
        {transferEntries.map(([key, val]) => (
          <div className="transfer-row" key={key}>
            <span className="transfer-name">{TRANSFER_LABELS[key] ?? key}</span>
            <div className="bar-track" aria-hidden="true">
              <div
                className={`bar-fill ${barTone(val)}`}
                style={{ width: `${Math.round(val * 100)}%` }}
              />
            </div>
            <span className="transfer-val">{formatPercent(val)}</span>
          </div>
        ))}
      </div>
    </section>
  );
}
