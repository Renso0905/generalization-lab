import {
  formatContenderLabel,
  formatGateMargin,
  formatPercent,
  getBracketStandings,
} from '../lib/analytics';
import type { BracketStandings, RunSummary } from '../lib/types';

interface BracketsViewProps {
  run: RunSummary;
}

function BracketSection({ standing }: { standing: BracketStandings }) {
  const { bracket, entries, winner_contender_id: winnerId, passed_count: passedCount } = standing;
  const g = bracket.gates;
  const capLabel =
    bracket.max_epochs != null
      ? `k <= ${bracket.max_k_shots} examples · <= ${bracket.max_epochs} epochs`
      : `k <= ${bracket.max_k_shots} examples/concept`;

  return (
    <section className="bracket-block" aria-label={bracket.name}>
      <div className="bracket-header">
        <div>
          <span className="hero-stat-label">Dual Cap: {capLabel}</span>
          <h3 className="section-heading bracket-title">{bracket.name}</h3>
          {bracket.description && <p className="section-note">{bracket.description}</p>}
        </div>
        <div className="bracket-verdict">
          <span className="hero-stat-label">Bracket Title</span>
          <span className={`gap-badge ${winnerId ? 'clean' : 'high-cheat'}`}>
            {winnerId ? `WINNER · ${passedCount} passed` : 'UNCLAIMED · 0 passed all gates'}
          </span>
        </div>
      </div>

      <div className="gate-thresholds" aria-label="Required passing gates">
        <span>Tier 1 &gt;= {formatPercent(g.min_tier1)}</span>
        <span>Tier 2 &gt;= {formatPercent(g.min_tier2)}</span>
        <span>Tier 3 &gt;= {formatPercent(g.min_tier3)}</span>
        <span>Focus &gt;= {formatPercent(g.min_focus)}</span>
        <span>Drop &lt;= {formatPercent(g.max_gap)}</span>
      </div>

      {entries.length === 0 ? (
        <p className="section-note">No eligible checkpoints ran within {capLabel}.</p>
      ) : (
        <div className="table-wrap">
          <table className="lab-table">
            <thead>
              <tr>
                <th>Contender</th>
                <th className="num">Budget Used</th>
                <th>Verdict</th>
                <th className="num">Gates</th>
                <th>Gate Breakdown (Actual / Margin)</th>
              </tr>
            </thead>
            <tbody>
              {entries.map((entry) => (
                <tr key={entry.contender_id}>
                  <td>{formatContenderLabel(entry.model_name, entry.method_name)}</td>
                  <td className="num">{entry.contender_id.split('__').slice(2).join(' · ') || `k=${entry.k_shots}`}</td>
                  <td>
                    <span
                      className={`gap-badge ${
                        entry.status === 'PASS'
                          ? 'clean'
                          : entry.gates_passed >= 3
                            ? 'moderate'
                            : 'high-cheat'
                      }`}
                    >
                      {entry.status}
                    </span>
                  </td>
                  <td className="num">
                    {entry.gates_passed}/{entry.gates_total}
                  </td>
                  <td>
                    <div className="gate-pill-row">
                      {entry.gate_results.map((gr) => (
                        <span
                          key={gr.gate_id}
                          className={`gate-chip ${gr.passed ? 'pass' : 'fail'}`}
                          title={`${gr.label}: ${formatPercent(gr.actual)} (${gr.comparator} ${formatPercent(gr.threshold)})`}
                        >
                          {gr.gate_id}: {formatPercent(gr.actual)} ({formatGateMargin(gr)})
                        </span>
                      ))}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

export function BracketsView({ run }: BracketsViewProps) {
  const standings = getBracketStandings(run);
  const claimedCount = standings.filter((s) => s.winner_contender_id !== null).length;

  return (
    <section aria-label="Training Weight Class Brackets">
      <div className="hero-summary">
        <div className="hero-verdict">
          <div className="hero-stat-label">3 Dual-Cap Training Weight Classes (brackets.json)</div>
          <div className="hero-stat-value">
            {claimedCount} / {standings.length} Brackets Claimed
          </div>
          <p className="section-note">
            Every weight class uses the exact same 5 graduation gates—only the allowed training
            budget changes (Lightweight: k&lt;=2 &amp; &lt;=15 epochs; Middleweight: k&lt;=5 &amp;
            &lt;=35 epochs; Heavyweight: k&lt;=10 &amp; &lt;=70 epochs).
          </p>
        </div>
        <div>
          <div className="hero-stat-label">Editing Bracket Rules</div>
          <p className="section-note">
            Customize weight classes and pass thresholds in <code>brackets.json</code> (or pass{' '}
            <code>--brackets-config &lt;path&gt;</code> to the CLI) without changing engine code.
          </p>
        </div>
      </div>

      {standings.map((standing) => (
        <BracketSection key={standing.bracket.id} standing={standing} />
      ))}
    </section>
  );
}
