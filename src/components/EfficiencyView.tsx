import { useState } from 'react';

import {
  buildLearningCurves,
  contendersAtKShot,
  formatContenderLabel,
  formatPercent,
  getBracketStandings,
  minShotsToPass,
} from '../lib/analytics';
import type { RunSummary } from '../lib/types';

interface EfficiencyViewProps {
  run: RunSummary;
}

const SERIES_COLORS = [
  'var(--accent-series-a)',
  'var(--accent-series-b)',
  'var(--accent-series-c)',
  'var(--accent-series-d)',
];

export function EfficiencyView({ run }: EfficiencyViewProps) {
  const [metric, setMetric] = useState<'tier1' | 'tier2' | 'tier3' | 'focus'>('tier1');
  const curves = buildLearningCurves(run);
  const maxK = Math.max(...run.k_shots);
  const latestRows = contendersAtKShot(run, maxK);
  const primaryGates = getBracketStandings(run)[0]?.bracket.gates;
  const tier1Goal = primaryGates?.min_tier1 ?? 0.8;
  const tier3Goal = primaryGates?.min_tier3 ?? 0.65;

  const width = 680;
  const height = 260;
  const padL = 48;
  const padR = 24;
  const padT = 20;
  const padB = 36;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const kValues = run.k_shots.slice().sort((a, b) => a - b);
  const xForK = (k: number): number => {
    if (kValues.length <= 1) return padL + plotW / 2;
    const idx = kValues.indexOf(k);
    return padL + (idx / (kValues.length - 1)) * plotW;
  };
  const yForVal = (v: number): number => padT + (1 - Math.max(0, Math.min(1, v))) * plotH;

  return (
    <section aria-label="Information and Processing Efficiency">
      <h2 className="section-heading">Information Efficiency (Few-Shot Learning Curves)</h2>
      <p className="section-note">
        Measures how few training examples per concept (k = {kValues.join(', ')}) each model needs to pass each tier.
      </p>

      <div className="shot-switcher" role="group" aria-label="Curve metric">
        {(
          [
            ['tier1', 'Tier 1 Anti-Cheat'],
            ['tier2', 'Tier 2 Novelty'],
            ['tier3', 'Tier 3 Cross-Task'],
            ['focus', 'Focus Score'],
          ] as const
        ).map(([key, label]) => (
          <button
            key={key}
            type="button"
            className={`shot-pill ${metric === key ? 'active' : ''}`}
            onClick={() => setMetric(key)}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="chart-panel">
        <svg
          className="chart-svg"
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label={`Few-shot learning curve for ${metric}`}
        >
          {[0, 0.25, 0.5, 0.75, 1].map((tick) => (
            <g key={tick}>
              <line
                x1={padL}
                y1={yForVal(tick)}
                x2={width - padR}
                y2={yForVal(tick)}
                stroke="var(--border-rule)"
                strokeWidth="1"
              />
              <text
                x={padL - 8}
                y={yForVal(tick) + 4}
                textAnchor="end"
                fontSize="11"
                fill="var(--ink-muted)"
                fontFamily="var(--font-mono)"
              >
                {Math.round(tick * 100)}%
              </text>
            </g>
          ))}

          {kValues.map((k) => (
            <text
              key={k}
              x={xForK(k)}
              y={height - 10}
              textAnchor="middle"
              fontSize="12"
              fill="var(--ink-secondary)"
              fontFamily="var(--font-mono)"
            >
              k={k}
            </text>
          ))}

          {curves.map((series, idx) => {
            const color = SERIES_COLORS[idx % SERIES_COLORS.length];
            const pts = series.points.map((pt) => `${xForK(pt.kShots)},${yForVal(pt[metric])}`).join(' ');
            return (
              <g key={series.seriesKey}>
                <polyline fill="none" stroke={color} strokeWidth="2.5" points={pts} />
                {series.points.map((pt) => (
                  <circle
                    key={pt.kShots}
                    cx={xForK(pt.kShots)}
                    cy={yForVal(pt[metric])}
                    r="4"
                    fill={color}
                  />
                ))}
              </g>
            );
          })}
        </svg>

        <div className="chart-legend">
          {curves.map((series, idx) => {
            const color = SERIES_COLORS[idx % SERIES_COLORS.length];
            const passT1 = minShotsToPass(series, 'tier1', tier1Goal);
            const passT3 = minShotsToPass(series, 'tier3', tier3Goal);
            return (
              <span key={series.seriesKey}>
                <span className="legend-swatch" style={{ backgroundColor: color }} />
                {series.label} (T1&gt;={Math.round(tier1Goal * 100)}%: {passT1 ? `k=${passT1}` : '—'}, T3&gt;=
                {Math.round(tier3Goal * 100)}%: {passT3 ? `k=${passT3}` : '—'})
              </span>
            );
          })}
        </div>
      </div>

      <h2 className="section-heading">Processing Efficiency (k={maxK})</h2>
      <p className="section-note">
        Laptop-budget compute footprint: trainable weights, optimization steps, wall-clock training time, and median inference latency.
      </p>

      <div className="table-wrap">
        <table className="lab-table">
          <thead>
            <tr>
              <th>Model &amp; Method</th>
              <th className="num">Params</th>
              <th className="num">Train Steps</th>
              <th className="num">Train Time (s)</th>
              <th className="num">Inference (ms)</th>
              <th className="num">Tier 1</th>
              <th className="num">Tier 3</th>
            </tr>
          </thead>
          <tbody>
            {latestRows.map((row) => (
              <tr key={row.contender_id}>
                <td>{formatContenderLabel(row.model_name, row.method_name)}</td>
                <td className="num">{row.parameter_count.toLocaleString()}</td>
                <td className="num">{row.train_steps}</td>
                <td className="num">{row.train_time_sec.toFixed(2)}</td>
                <td className="num">{row.inference_ms_per_sample.toFixed(2)}</td>
                <td className="num">{formatPercent(row.tier1_macro)}</td>
                <td className="num">{formatPercent(row.tier3_macro)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
