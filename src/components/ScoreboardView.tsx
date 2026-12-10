import {
  contendersAtKShot,
  formatContenderLabel,
  formatPercent,
} from '../lib/analytics';
import type { ContenderReport, RunSummary } from '../lib/types';

interface ScoreboardViewProps {
  run: RunSummary;
  selectedK: number;
  onSelectK: (k: number) => void;
}

function gapClass(gap: number): string {
  if (gap >= 0.35) return 'high-cheat';
  if (gap >= 0.15) return 'moderate';
  return 'clean';
}

function barTone(value: number): string {
  if (value >= 0.7) return '';
  if (value >= 0.4) return 'warn';
  return 'danger';
}

function BreakdownList({
  title,
  entries,
}: {
  title: string;
  entries: Array<[string, number]>;
}) {
  return (
    <div>
      <h3 className="section-heading">{title}</h3>
      {entries.map(([name, val]) => (
        <div className="bar-row" key={name}>
          <span>{name}</span>
          <div className="bar-track" aria-hidden="true">
            <div
              className={`bar-fill ${barTone(val)}`}
              style={{ width: `${Math.round(val * 100)}%` }}
            />
          </div>
          <span>{formatPercent(val)}</span>
        </div>
      ))}
    </div>
  );
}

export function ScoreboardView({ run, selectedK, onSelectK }: ScoreboardViewProps) {
  const rows: ContenderReport[] = contendersAtKShot(run, selectedK);
  const leader = rows[0];
  const worstCheat = rows
    .slice()
    .sort((a, b) => b.generalization_gap - a.generalization_gap)[0];

  return (
    <section aria-label="Generalization Scoreboard">
      <div className="shot-switcher" role="group" aria-label="Training examples per concept">
        <span className="hero-stat-label">Training shots (k):</span>
        {run.k_shots.map((k) => (
          <button
            key={k}
            type="button"
            className={`shot-pill ${k === selectedK ? 'active' : ''}`}
            onClick={() => onSelectK(k)}
          >
            k={k}
          </button>
        ))}
      </div>

      {leader && worstCheat && (
        <div className="hero-summary">
          <div className="hero-verdict">
            <div className="hero-stat-label">Top Generalizer at k={selectedK}</div>
            <div className="hero-stat-value">
              {formatPercent(leader.tier1_macro)} Tier 1 · {formatPercent(leader.tier3_macro)} Tier 3
            </div>
            <p className="section-note">
              <strong>{formatContenderLabel(leader.model_name, leader.method_name)}</strong> holds a{' '}
              {formatPercent(leader.generalization_gap)} Clean-to-Tier-1 gap with{' '}
              {formatPercent(leader.mean_focus_score)} mean target Focus Score.
            </p>
          </div>
          <div>
            <div className="hero-stat-label">Strongest Shortcut Cheating Signal</div>
            <div className="hero-stat-row">
              <div className="mini-metric">
                <span className="hero-stat-label">Generalization Gap</span>
                <span className="mini-metric-val danger">
                  {formatPercent(worstCheat.generalization_gap)}
                </span>
              </div>
              <div className="mini-metric">
                <span className="hero-stat-label">Trap Capture</span>
                <span className="mini-metric-val danger">
                  {formatPercent(worstCheat.trap_capture_rate)}
                </span>
              </div>
              <div className="mini-metric">
                <span className="hero-stat-label">Lock Focus</span>
                <span className="mini-metric-val">
                  {formatPercent(worstCheat.mand_lock_focus_score)}
                </span>
              </div>
            </div>
            <p className="section-note">
              Observed on {formatContenderLabel(worstCheat.model_name, worstCheat.method_name)} (
              {formatPercent(worstCheat.clean_macro)} Clean vs. {formatPercent(worstCheat.tier1_macro)} Tier 1).
            </p>
          </div>
        </div>
      )}

      <h2 className="section-heading">Tier 1–3 Comparison Matrix</h2>
      <p className="section-note">
        Clean accuracy uses training confounders; Tier 1 swaps backgrounds/doors and inserts shortcut traps;
        Tier 2 tests &ldquo;I don&rsquo;t know&rdquo; novelty boundaries; Tier 3 measures zero-shot cross-task transfer.
      </p>

      <div className="table-wrap">
        <table className="lab-table">
          <thead>
            <tr>
              <th>Model &amp; Method</th>
              <th className="num">Clean</th>
              <th className="num">Tier 1</th>
              <th className="num">Gap</th>
              <th className="num">Trap Err</th>
              <th className="num">Tier 2 OOD</th>
              <th className="num">Tier 3</th>
              <th className="num">Focus</th>
              <th className="num">Params</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.contender_id}>
                <td>{formatContenderLabel(row.model_name, row.method_name)}</td>
                <td className="num">{formatPercent(row.clean_macro)}</td>
                <td className="num">{formatPercent(row.tier1_macro)}</td>
                <td className="num">
                  <span className={`gap-badge ${gapClass(row.generalization_gap)}`}>
                    -{formatPercent(row.generalization_gap)}
                  </span>
                </td>
                <td className="num">{formatPercent(row.trap_capture_rate)}</td>
                <td className="num">
                  {formatPercent(row.tier2_abstention_acc)} ({row.tier2_ood_auroc.toFixed(2)})
                </td>
                <td className="num">{formatPercent(row.tier3_macro)}</td>
                <td className="num">{formatPercent(row.mean_focus_score)}</td>
                <td className="num">{row.parameter_count.toLocaleString()}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {leader && (
        <div className="breakdown-grid">
          <BreakdownList
            title={`Tier 1 by Task (${formatContenderLabel(leader.model_name, leader.method_name)})`}
            entries={Object.entries(leader.tier1_by_task)}
          />
          <BreakdownList
            title="Tier 3 Zero-Shot Cross-Task Transfer"
            entries={Object.entries(leader.tier3_by_transfer)}
          />
        </div>
      )}
    </section>
  );
}
