import { useState } from 'react';

import {
  contendersAtKShot,
  formatContenderLabel,
  formatGeneralizationShift,
  formatPercent,
  generalizationProbeRate,
} from '../lib/analytics';
import type { ContenderReport, RunSummary } from '../lib/types';
import { ModelReportCard } from './ModelReportCard';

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

export function ScoreboardView({ run, selectedK, onSelectK }: ScoreboardViewProps) {
  const rows: ContenderReport[] = contendersAtKShot(run, selectedK);
  const [selectedId, setSelectedId] = useState<string>('');

  const selectedModel =
    rows.find((r) => r.contender_id === selectedId) ?? rows[0];

  const handleSelectK = (k: number) => {
    onSelectK(k);
    setSelectedId('');
  };

  return (
    <section aria-label="Generalization Scoreboard">
      <div className="shot-switcher" role="group" aria-label="Training examples per concept">
        <span className="hero-stat-label">Training shots (k):</span>
        {run.k_shots.map((k) => (
          <button
            key={k}
            type="button"
            className={`shot-pill ${k === selectedK ? 'active' : ''}`}
            onClick={() => handleSelectK(k)}
          >
            k={k}
          </button>
        ))}
      </div>

      <h2 className="section-heading">All Models at k={selectedK} — Click Any Model to Inspect</h2>
      <p className="section-note">
        <strong>Baseline (Clean)</strong> = same backgrounds/doors as training.{' '}
        <strong>Tier 1 Generalization</strong> = change from Baseline to swapped-background Tier 1 (closer to 0% = less cheating).{' '}
        <strong>Generalization Probe</strong> = % of trap-distractor 3-choice probes the model passed.
      </p>

      <div className="table-wrap">
        <table className="lab-table">
          <thead>
            <tr>
              <th>Model &amp; Method</th>
              <th className="num">Baseline</th>
              <th className="num">Tier 1</th>
              <th className="num">Tier 1 Gen.</th>
              <th className="num">Gen. Probe</th>
              <th className="num">Tier 2</th>
              <th className="num">Tier 3</th>
              <th className="num">Focus</th>
              <th className="num">Params</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => {
              const isSelected = selectedModel?.contender_id === row.contender_id;
              return (
                <tr
                  key={row.contender_id}
                  className={isSelected ? 'selected-row' : ''}
                >
                  <td>
                    <button
                      type="button"
                      className={`row-pick-btn ${isSelected ? 'active' : ''}`}
                      onClick={() => setSelectedId(row.contender_id)}
                      aria-pressed={isSelected}
                    >
                      {formatContenderLabel(row.model_name, row.method_name)}
                    </button>
                  </td>
                  <td className="num">{formatPercent(row.clean_macro)}</td>
                  <td className="num">{formatPercent(row.tier1_macro)}</td>
                  <td className="num">
                    <span className={`gap-badge ${gapClass(row.generalization_gap)}`}>
                      {formatGeneralizationShift(row.generalization_gap)}
                    </span>
                  </td>
                  <td className="num">{formatPercent(generalizationProbeRate(row))}</td>
                  <td className="num">{formatPercent(row.tier2_abstention_acc)}</td>
                  <td className="num">{formatPercent(row.tier3_macro)}</td>
                  <td className="num">{formatPercent(row.mean_focus_score)}</td>
                  <td className="num">{row.parameter_count.toLocaleString()}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {selectedModel && <ModelReportCard model={selectedModel} />}
    </section>
  );
}
