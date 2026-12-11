import {
  buildModelTaskMatrix,
  formatContenderLabel,
  formatGeneralizationShift,
  formatPercent,
  generalizationProbeRate,
  TRANSFER_LABELS,
} from '../lib/analytics';
import type { ContenderReport } from '../lib/types';

interface ModelReportCardProps {
  model: ContenderReport;
}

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

export function ModelReportCard({ model }: ModelReportCardProps) {
  const rows = buildModelTaskMatrix(model);
  const transferEntries = Object.entries(model.tier3_by_transfer);
  const probeRate = generalizationProbeRate(model);

  return (
    <section className="report-card" aria-label="Selected Model Report Card">
      <div className="report-card-header">
        <div>
          <span className="hero-stat-label">Selected Model Report Card</span>
          <h2 className="section-heading bracket-title">
            {formatContenderLabel(model.model_name, model.method_name)} (k={model.k_shots})
          </h2>
          <p className="section-note">
            Task-by-task accuracy across every exam phase, plus model size, training time, and speed.
          </p>
        </div>
      </div>

      <dl className="spec-strip">
        <div className="spec-item">
          <dt>Parameters</dt>
          <dd>{model.parameter_count.toLocaleString()}</dd>
        </div>
        <div className="spec-item">
          <dt>Training Budget</dt>
          <dd>
            k={model.k_shots} · {model.train_steps} steps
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
          <dt>Tier 1 Generalization</dt>
          <dd>{formatGeneralizationShift(model.generalization_gap)}</dd>
        </div>
        <div className="spec-item">
          <dt>Generalization Probe</dt>
          <dd>{formatPercent(probeRate)}</dd>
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
              <th className="num">Tier 1 (Anti-Cheat)</th>
              <th className="num">Tier 1 Generalization</th>
              <th className="num">Tier 2 (&ldquo;I Don&rsquo;t Know&rdquo;)</th>
              <th className="num">Focus Score</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.taskId}>
                <td>{r.taskLabel}</td>
                <td className="num">{formatPercent(r.clean)}</td>
                <td className="num">{formatPercent(r.tier1)}</td>
                <td className="num">
                  <span className={`gap-badge ${dropBadgeClass(r.drop)}`}>
                    {formatGeneralizationShift(r.drop)}
                  </span>
                </td>
                <td className="num">{formatPercent(r.tier2)}</td>
                <td className="num">{r.focus !== null ? formatPercent(r.focus) : '—'}</td>
              </tr>
            ))}
          </tbody>
          <tfoot>
            <tr className="summary-row">
              <td>Overall Average</td>
              <td className="num">{formatPercent(model.clean_macro)}</td>
              <td className="num">{formatPercent(model.tier1_macro)}</td>
              <td className="num">
                <span className={`gap-badge ${dropBadgeClass(model.generalization_gap)}`}>
                  {formatGeneralizationShift(model.generalization_gap)}
                </span>
              </td>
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
