import { useState } from 'react';

import { extractHeatmaps, formatPercent } from '../lib/analytics';
import type { RunSummary } from '../lib/types';

interface HeatmapInspectorProps {
  run: RunSummary;
}

export function HeatmapInspector({ run }: HeatmapInspectorProps) {
  const [contenderFilter, setContenderFilter] = useState<string>('all');
  const [taskFilter, setTaskFilter] = useState<string>('all');
  const [sortBy, setSortBy] = useState<'worst_focus' | 'best_focus' | 'errors_first'>('worst_focus');

  const contenderOptions = run.contenders.filter((c) =>
    c.heatmaps.some((h) => h.image_rel_path && h.image_rel_path.trim().length > 0),
  );
  const heatmaps = extractHeatmaps(run, {
    contenderFilter,
    taskFilter,
    sortBy,
    onlyWithImages: true,
  });

  return (
    <section aria-label="Cheating Heatmap Inspector">
      <h2 className="section-heading">Cheating Heatmaps &amp; Exact Focus Score</h2>
      <p className="section-note">
        Each inspection strip shows [Original Stimulus | Exact Target/Lock Mask | Grad-CAM Heatmap].
        Low Focus Scores expose stimulus overselectivity—models staring at backgrounds or door colors instead of the target object or lock.
      </p>

      <div className="controls-row">
        <div className="run-selector">
          <label htmlFor="hm-contender">Contender</label>
          <select
            id="hm-contender"
            className="lab-select"
            value={contenderFilter}
            onChange={(e) => setContenderFilter(e.target.value)}
          >
            <option value="all">All contenders with heatmaps</option>
            {contenderOptions.map((c) => (
              <option key={c.contender_id} value={c.contender_id}>
                {c.contender_id}
              </option>
            ))}
          </select>
        </div>

        <div className="run-selector">
          <label htmlFor="hm-task">Task</label>
          <select
            id="hm-task"
            className="lab-select"
            value={taskFilter}
            onChange={(e) => setTaskFilter(e.target.value)}
          >
            <option value="all">All heatmap tasks</option>
            <option value="mand">Mand (Door &amp; Locks)</option>
            <option value="tact">Tact (Objects)</option>
            <option value="mutual">Mutual Entailment (Letters)</option>
            <option value="combinatorial">Combinatorial Entailment (Numbers)</option>
          </select>
        </div>

        <div className="run-selector">
          <label htmlFor="hm-sort">Sort order</label>
          <select
            id="hm-sort"
            className="lab-select"
            value={sortBy}
            onChange={(e) =>
              setSortBy(e.target.value as 'worst_focus' | 'best_focus' | 'errors_first')
            }
          >
            <option value="worst_focus">Worst shortcut cheats first</option>
            <option value="errors_first">Wrong predictions first</option>
            <option value="best_focus">Highest target focus first</option>
          </select>
        </div>
      </div>

      {heatmaps.length === 0 ? (
        <div className="empty-callout">
          No heatmap PNG strips are attached to this preview run yet. Generate a live benchmark run with:
          <br />
          <code>.\.venv\Scripts\python.exe -m engine.cli run --k-shots 2,5,10 --epoch-checkpoints 15,35,70 --eval-episodes 80 --run-id lab-v4</code>
        </div>
      ) : (
        <div className="heatmap-list">
          {heatmaps.map((item) => (
            <article className="heatmap-entry" key={item.sample_id}>
              {item.image_rel_path && (
                <img
                  className="heatmap-strip"
                  src={`/${item.image_rel_path}`}
                  alt={`Original, target mask, and Grad-CAM heatmap for ${item.concept_id} on ${item.confounder_name}`}
                />
              )}
              <div className="heatmap-caption">
                <strong>
                  {item.task.toUpperCase()} · {item.concept_id}
                </strong>
                <span
                  className={`gap-badge ${
                    item.focus_score < 0.25
                      ? 'high-cheat'
                      : item.focus_score < 0.5
                        ? 'moderate'
                        : 'clean'
                  }`}
                >
                  Focus {formatPercent(item.focus_score)}
                </span>
              </div>
              <p className="heatmap-meta">
                Confounder: <strong>{item.confounder_name}</strong> · Target area:{' '}
                {formatPercent(item.target_area_ratio)}
                <br />
                Predicted: <strong>{item.predicted_label}</strong> (truth: {item.ground_truth_label}){' '}
                {item.is_correct ? '[Correct]' : '[Trap/Error]'}
              </p>
            </article>
          ))}
        </div>
      )}
    </section>
  );
}
