import { useState } from 'react';

import {
  contenderEpochs,
  contendersAtSlice,
  formatContenderLabel,
  formatGeneralizationShift,
  formatPercent,
  generalizationProbeRate,
  getEpochCheckpoints,
  weakestTaskScore,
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
  const epochOptions = getEpochCheckpoints(run);
  const [selectedEpoch, setSelectedEpoch] = useState<number>(Math.max(...epochOptions));
  const activeEpoch = epochOptions.includes(selectedEpoch)
    ? selectedEpoch
    : Math.max(...epochOptions);

  const rows: ContenderReport[] = contendersAtSlice(run, selectedK, activeEpoch);
  const [selectedId, setSelectedId] = useState<string>('');

  const selectedModel =
    run.contenders.find((r) => r.contender_id === selectedId) ?? rows[0];

  const handleSelectK = (k: number) => {
    onSelectK(k);
    setSelectedId('');
  };

  const handleSelectEpoch = (ep: number) => {
    setSelectedEpoch(ep);
    setSelectedId('');
  };

  const handlePickCheckpoint = (contenderId: string) => {
    const found = run.contenders.find((r) => r.contender_id === contenderId);
    if (found) {
      onSelectK(found.k_shots);
      setSelectedEpoch(contenderEpochs(found));
      setSelectedId(found.contender_id);
    }
  };

  return (
    <section aria-label="Generalization Scoreboard">
      <div className="slice-bar">
        <div className="shot-switcher" role="group" aria-label="Training examples per concept">
          <span className="hero-stat-label">Examples (k):</span>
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

        {epochOptions.length > 1 && (
          <div className="shot-switcher" role="group" aria-label="Training epoch checkpoints">
            <span className="hero-stat-label">Epochs:</span>
            {epochOptions.map((ep) => (
              <button
                key={ep}
                type="button"
                className={`shot-pill ${ep === activeEpoch ? 'active' : ''}`}
                onClick={() => handleSelectEpoch(ep)}
              >
                {ep} ep
              </button>
            ))}
          </div>
        )}
      </div>

      <h2 className="section-heading">
        All Models at k={selectedK}, {activeEpoch} Epochs — Click Any Model to Inspect
      </h2>
      <p className="section-note">
        <strong>Baseline (Clean)</strong> = same backgrounds/doors as training.{' '}
        <strong>Generalization Drop</strong> = change from Baseline to swapped-background Tier 1 (closer to 0% = less cheating).{' '}
        <strong>Generalization Probe</strong> = % of trap-distractor 3-choice probes the model passed.
      </p>

      <div className="table-wrap">
        <table className="lab-table">
          <thead>
            <tr>
              <th>Model &amp; Method</th>
              <th className="num">Baseline</th>
              <th className="num">Gen. Drop</th>
              <th className="num">Tier 1</th>
              <th className="num">Gen. Probe</th>
              <th className="num">Tier 2</th>
              <th className="num">Tier 3</th>
              <th className="num">Focus</th>
              <th className="num">Params</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => {
              const isSelected =
                selectedModel?.model_name === row.model_name &&
                selectedModel?.method_name === row.method_name;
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
                  <td className="num">
                    <span className={`gap-badge ${gapClass(row.generalization_gap)}`}>
                      {formatGeneralizationShift(row.generalization_gap)}
                    </span>
                  </td>
                  <td
                    className="num"
                    title={(() => {
                      const w = weakestTaskScore(row.tier1_by_task);
                      return w
                        ? `Macro avg ${formatPercent(row.tier1_macro)} · weakest task: ${w.task} ${formatPercent(w.value)} (bracket gate checks every task >= 80%)`
                        : undefined;
                    })()}
                  >
                    {formatPercent(row.tier1_macro)}
                  </td>
                  <td className="num">
                    {(() => {
                      const probe = generalizationProbeRate(row);
                      return probe !== null ? formatPercent(probe) : 'Not available';
                    })()}
                  </td>
                  <td
                    className="num"
                    title={(() => {
                      const w = weakestTaskScore(row.tier2_by_task);
                      return w
                        ? `Macro avg ${formatPercent(row.tier2_abstention_acc)} · weakest task: ${w.task} ${formatPercent(w.value)} (bracket gate checks every task >= 80%)`
                        : undefined;
                    })()}
                  >
                    {formatPercent(row.tier2_abstention_acc)}
                  </td>
                  <td className="num">{formatPercent(row.tier3_macro)}</td>
                  <td className="num">{formatPercent(row.mean_focus_score)}</td>
                  <td className="num">{row.parameter_count.toLocaleString()}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {selectedModel && (
        <ModelReportCard
          run={run}
          model={selectedModel}
          onSelectCheckpoint={handlePickCheckpoint}
        />
      )}
    </section>
  );
}
