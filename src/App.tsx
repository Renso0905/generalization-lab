import { useEffect, useState } from 'react';

import { BracketsView } from './components/BracketsView';
import { EfficiencyView } from './components/EfficiencyView';
import { HeatmapInspector } from './components/HeatmapInspector';
import { ScoreboardView } from './components/ScoreboardView';
import { SAMPLE_RUN_SUMMARY } from './lib/sampleRun';
import type { RunIndex, RunIndexEntry, RunSummary } from './lib/types';

type ActiveTab = 'scoreboard' | 'brackets' | 'heatmaps' | 'efficiency';

export function App() {
  const [runs, setRuns] = useState<RunIndexEntry[]>([]);
  const [activeRunId, setActiveRunId] = useState<string>(SAMPLE_RUN_SUMMARY.run_id);
  const [runData, setRunData] = useState<RunSummary>(SAMPLE_RUN_SUMMARY);
  const [selectedK, setSelectedK] = useState<number>(
    Math.max(...SAMPLE_RUN_SUMMARY.k_shots),
  );
  const [tab, setTab] = useState<ActiveTab>('scoreboard');

  useEffect(() => {
    let cancelled = false;
    fetch('/runs/index.json')
      .then((res) => (res.ok ? res.json() : null))
      .then((index: RunIndex | null) => {
        if (cancelled || !index || !Array.isArray(index.runs) || index.runs.length === 0) return;
        setRuns(index.runs);
        setActiveRunId(index.runs[0].run_id);
      })
      .catch(() => {
        // Fallback silently to bundled preview run when offline or before first CLI run
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    const entry = runs.find((r) => r.run_id === activeRunId);
    if (!entry) return;
    let cancelled = false;
    fetch(`/${entry.summary_path}`)
      .then((res) => (res.ok ? res.json() : null))
      .then((summary: RunSummary | null) => {
        if (cancelled || !summary) return;
        setRunData(summary);
        setSelectedK(Math.max(...summary.k_shots));
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [activeRunId, runs]);

  return (
    <div className="lab-shell">
      <header className="lab-header">
        <div>
          <p className="lab-kicker">Phase 1 · PyTorch Generalization &amp; Transfer Bench</p>
          <h1 className="lab-title">Generalization Lab</h1>
          <p className="lab-subtitle">
            Measuring within-task anti-cheating, novelty boundaries, cross-task emergent transfer,
            and exact-mask Focus Scores across disjoint VB-MAPP tasks.
          </p>
        </div>

        <div className="run-selector">
          <label htmlFor="run-picker">Experiment Run</label>
          <select
            id="run-picker"
            className="lab-select"
            value={activeRunId}
            onChange={(e) => setActiveRunId(e.target.value)}
          >
            {runs.length === 0 ? (
              <option value={SAMPLE_RUN_SUMMARY.run_id}>
                {SAMPLE_RUN_SUMMARY.run_id} (built-in preview)
              </option>
            ) : (
              runs.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  {r.run_id} ({r.device})
                </option>
              ))
            )}
          </select>
        </div>
      </header>

      <nav className="lab-tabs" role="tablist" aria-label="Lab workspaces">
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'scoreboard'}
          className="tab-btn"
          onClick={() => setTab('scoreboard')}
        >
          Scoreboard &amp; Tiers
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'brackets'}
          className="tab-btn"
          onClick={() => setTab('brackets')}
        >
          Training Brackets
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'heatmaps'}
          className="tab-btn"
          onClick={() => setTab('heatmaps')}
        >
          Cheating Heatmaps
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'efficiency'}
          className="tab-btn"
          onClick={() => setTab('efficiency')}
        >
          Efficiency Curves
        </button>
      </nav>

      <div className="meta-strip">
        <span>
          Run: <strong>{runData.run_id}</strong>
        </span>
        <span>
          Device: <strong>{runData.device}</strong>
        </span>
        <span>
          Assets: <strong>{runData.assets_source}</strong>
        </span>
        <span>
          Shortcut Strength: <strong>{Math.round(runData.shortcut_strength * 100)}%</strong>
        </span>
        <span>
          Resolution: <strong>{runData.image_size}x{runData.image_size}</strong>
        </span>
      </div>

      <main>
        {tab === 'scoreboard' && (
          <ScoreboardView run={runData} selectedK={selectedK} onSelectK={setSelectedK} />
        )}
        {tab === 'brackets' && <BracketsView run={runData} />}
        {tab === 'heatmaps' && <HeatmapInspector run={runData} />}
        {tab === 'efficiency' && <EfficiencyView run={runData} />}
      </main>
    </div>
  );
}
