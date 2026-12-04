import { useEffect, useState, type FormEvent } from 'react'
import { MetricCard } from '../components/MetricCard'
import { PageHeader } from '../components/PageHeader'
import { Panel } from '../components/Panel'
import { StateNotice } from '../components/StateNotice'
import { apiRequest } from '../lib/apiClient'
import type { AnalyticsEvaluationReport, AnalyticsResponse } from '../types/api'

const PATTERN_LABELS: Record<string, string> = {
  cycle: 'Circular routing',
  'fan-in': 'Fan-in aggregation',
  'fan-out': 'Fan-out distribution',
  'layered-chain': 'Layered shell chains',
  'rapid-pass-through': 'Rapid pass-through',
  'high-velocity': 'High-velocity transfers',
}

const CASE_STATUS_LABELS: Record<string, string> = {
  open: 'Open',
  in_review: 'In Review',
  escalated: 'Escalated',
  closed_confirmed: 'Confirmed Muling',
  closed_false_positive: 'False Positive',
}

function formatCurrency(value: number): string {
  return new Intl.NumberFormat(undefined, {
    style: 'currency',
    currency: 'USD',
    maximumFractionDigits: 0,
  }).format(value)
}

function formatPercent(value: number | null | undefined): string {
  if (value == null) return 'N/A'
  return `${(value * 100).toFixed(1)}%`
}

function formatMs(value: number | null | undefined): string {
  if (value == null) return 'N/A'
  return `${value.toFixed(2)} ms`
}

function bucketTone(range: string): string {
  if (range === '75–89' || range === '90–100') return 'is-alert'
  if (range === '40–59' || range === '60–74') return 'is-review'
  return 'is-monitor'
}

export function AnalyticsPage() {
  const [data, setData] = useState<AnalyticsResponse | null>(null)
  const [isLoading, setIsLoading] = useState(true)
  const [isEvaluating, setIsEvaluating] = useState(false)
  const [seed, setSeed] = useState('42')
  const [split, setSplit] = useState<'test' | 'val'>('test')
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  useEffect(() => {
    let active = true
    void apiRequest<AnalyticsResponse>('/analytics')
      .then((response) => {
        if (!active) return
        setData(response)
        setError(null)
      })
      .catch((cause: unknown) => {
        if (active) setError(cause instanceof Error ? cause.message : 'Analytics data could not be loaded.')
      })
      .finally(() => {
        if (active) setIsLoading(false)
      })
    return () => {
      active = false
    }
  }, [])

  const runEvaluation = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    setError(null)
    setNotice(null)
    setIsEvaluating(true)
    try {
      const response = await apiRequest<{ aiEvaluation: AnalyticsEvaluationReport }>('/analytics/evaluate', {
        method: 'POST',
        body: JSON.stringify({
          dataset_seed: Number(seed) || 42,
          split,
        }),
      })
      setData((prev) => (prev ? { ...prev, aiEvaluation: response.aiEvaluation } : prev))
      setNotice(`Evaluated ${Object.keys(response.aiEvaluation.models_evaluated).length} model configurations on the "${split}" split (seed ${seed}).`)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Model evaluation failed.')
    } finally {
      setIsEvaluating(false)
    }
  }

  const overview = data?.overview
  const alertRate = overview && overview.totalTransactions > 0
    ? ((overview.alertCount / overview.totalTransactions) * 100).toFixed(1)
    : '0.0'

  const maxBucketCount = Math.max(1, ...(data?.scoreDistribution.map((b) => b.count) ?? [1]))
  const maxPatternCount = Math.max(1, ...Object.values(data?.patternBreakdown ?? { none: 1 }))
  const maxDailyCount = Math.max(1, ...(data?.dailyVolume.map((d) => d.count) ?? [1]))

  const ALIAS_KEYS = new Set(['transaction_classifier_only', 'anomaly_detector_only', 'gnn_only'])
  const evaluationRows = Object.entries(data?.aiEvaluation?.models_evaluated ?? {}).filter(
    ([key]) => !ALIAS_KEYS.has(key)
  )
  const evalConfig = data?.aiEvaluation?.comparison_summary?.evaluation_configuration
  const depthAblationRows = evalConfig?.gnn_depth_ablation ?? []
  const levelAblationRows = evalConfig?.gnn_level_ablation ?? []
  const perPatternRows = Object.entries(evalConfig?.per_pattern_recall ?? {})

  return (
    <>
      <PageHeader
        title="Analytics & Model Performance"
        description="Measured transaction risk telemetry, network pattern frequency, investigation case outcomes, and AI model evaluation benchmarks."
      />

      {error && <StateNotice title="Analytics data needs attention" description={error} variant="error" />}
      {notice && !error && <StateNotice title="Evaluation completed" description={notice} />}

      <div aria-label="Operational analytics summary" className="metric-grid">
        <MetricCard
          label="Transactions analyzed"
          value={overview ? `${overview.totalTransactions} (${formatCurrency(overview.totalVolume)})` : undefined}
          note={`${overview?.succeededAnalyses ?? 0} completed CSV network analyses`}
        />
        <MetricCard
          label="Mean risk score"
          marker="review"
          value={overview?.avgRiskScore != null ? `${overview.avgRiskScore.toFixed(1)} / 100` : isLoading ? undefined : 'N/A'}
          note={`${overview?.reviewCount ?? 0} Review · ${overview?.monitorCount ?? 0} Monitor`}
        />
        <MetricCard
          label="Investigation alert rate"
          marker="alert"
          value={overview ? `${alertRate}% (${overview.alertCount})` : undefined}
          note="Transactions scoring 75+ on fused risk"
        />
        <MetricCard
          label="Investigation cases"
          marker="monitor"
          value={overview ? `${overview.totalCases} (${overview.openCases} active)` : undefined}
          note={`${overview?.confirmedCases ?? 0} confirmed money-muling case(s)`}
        />
      </div>

      {isLoading && !data ? (
        <Panel title="Loading analytics">
          <div className="panel-body"><p className="state-description">Aggregating ledger telemetry and AI service metrics…</p></div>
        </Panel>
      ) : data && (
        <>
          <div className="analytics-grid">
            <Panel
              title="Risk score distribution"
              subtitle="Distribution of fused AI scores (0–100) across persisted transactions"
            >
              <div className="panel-body">
                <div className="bar-chart-list" role="list">
                  {data.scoreDistribution.map((bucket) => {
                    const widthPct = Math.round((bucket.count / maxBucketCount) * 100)
                    return (
                      <div className="bar-chart-row" key={bucket.range} role="listitem">
                        <span className="bar-chart-label">{bucket.range}</span>
                        <div className="bar-chart-track">
                          <div
                            className={`bar-chart-fill ${bucketTone(bucket.range)}`}
                            style={{ width: `${widthPct}%` }}
                          />
                        </div>
                        <span className="bar-chart-value">{bucket.count}</span>
                      </div>
                    )
                  })}
                </div>
              </div>
            </Panel>

            <Panel
              title="Detected graph pattern frequency"
              subtitle={`Total structural findings across ${data.overview.succeededAnalyses} completed CSV network analyses`}
            >
              <div className="panel-body">
                <div className="bar-chart-list" role="list">
                  {Object.entries(data.patternBreakdown).map(([pattern, count]) => {
                    const widthPct = Math.round((count / maxPatternCount) * 100)
                    return (
                      <div className="bar-chart-row" key={pattern} role="listitem">
                        <span className="bar-chart-label">{PATTERN_LABELS[pattern] ?? pattern}</span>
                        <div className="bar-chart-track">
                          <div className="bar-chart-fill is-accent" style={{ width: `${widthPct}%` }} />
                        </div>
                        <span className="bar-chart-value">{count}</span>
                      </div>
                    )
                  })}
                </div>
              </div>
            </Panel>
          </div>

          <div className="analytics-grid section-spacer">
            <Panel
              title="Live AI model telemetry"
              subtitle="Component availability and average risk scores across persisted transactions"
            >
              <div className="panel-body">
                <div className="telemetry-cards">
                  {data.modelTelemetry.map((model) => (
                    <div className="detail-tile" key={model.id}>
                      <span className="detail-tile-label">{model.label}</span>
                      <span className="detail-tile-value">
                        {model.avgScore != null ? `${model.avgScore.toFixed(1)} avg` : 'N/A'} · {model.availabilityRate}% coverage
                      </span>
                      <span className="table-secondary">{model.scoredCount} scored transactions</span>
                    </div>
                  ))}
                </div>
              </div>
            </Panel>

            <Panel
              title="Investigation case workflow breakdown"
              subtitle="Distribution of tracked investigation cases by current analyst status"
            >
              <div className="panel-body">
                <div className="telemetry-cards">
                  {Object.entries(data.caseMetrics).map(([statusKey, count]) => (
                    <div className="detail-tile" key={statusKey}>
                      <span className="detail-tile-label">{CASE_STATUS_LABELS[statusKey] ?? statusKey}</span>
                      <span className="detail-tile-value">{count}</span>
                    </div>
                  ))}
                </div>
              </div>
            </Panel>
          </div>

          <div className="analytics-grid section-spacer">
            <Panel
              title="Channel risk & volume breakdown"
              subtitle="Transaction volume, alert rate, and mean score by payment channel"
            >
              {data.channelBreakdown.length ? (
                <div aria-labelledby="channel-table-caption" className="table-scroll" role="region" tabIndex={0}>
                  <table className="data-table">
                    <caption className="visually-hidden" id="channel-table-caption">
                      Channel breakdown table
                    </caption>
                    <thead>
                      <tr>
                        <th scope="col">Channel</th>
                        <th scope="col">Count</th>
                        <th scope="col">Total volume</th>
                        <th scope="col">Mean risk</th>
                        <th scope="col">Alerts</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.channelBreakdown.map((row) => (
                        <tr key={row.channel}>
                          <td><strong>{row.channel}</strong></td>
                          <td>{row.count}</td>
                          <td>{formatCurrency(row.totalAmount)}</td>
                          <td>{row.avgRiskScore != null ? `${row.avgRiskScore.toFixed(1)} / 100` : 'N/A'}</td>
                          <td>{row.alertCount}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="panel-body"><p className="state-description">No channel records available yet.</p></div>
              )}
            </Panel>

            <Panel
              title="Daily transaction & alert trend"
              subtitle="Chronological activity grouped by transaction date (UTC)"
            >
              {data.dailyVolume.length ? (
                <div aria-labelledby="daily-table-caption" className="table-scroll" role="region" tabIndex={0}>
                  <table className="data-table">
                    <caption className="visually-hidden" id="daily-table-caption">
                      Daily transaction and alert trend
                    </caption>
                    <thead>
                      <tr>
                        <th scope="col">Date (UTC)</th>
                        <th scope="col">Volume bar</th>
                        <th scope="col">TX</th>
                        <th scope="col">Alerts</th>
                        <th scope="col">Amount</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.dailyVolume.map((day) => {
                        const pct = Math.round((day.count / maxDailyCount) * 100)
                        return (
                          <tr key={day.date}>
                            <td><strong>{day.date}</strong></td>
                            <td className="trend-bar-cell">
                              <div className="bar-chart-track">
                                <div className="bar-chart-fill is-accent" style={{ width: `${pct}%` }} />
                              </div>
                            </td>
                            <td>{day.count}</td>
                            <td>{day.alertCount}</td>
                            <td>{formatCurrency(day.totalAmount)}</td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="panel-body"><p className="state-description">No transaction timestamps available yet.</p></div>
              )}
            </Panel>
          </div>

          <div className="section-spacer">
            <Panel
              title="Measured AI model evaluation benchmark"
              subtitle={
                data.aiEvaluation
                  ? `AI Service evaluation (${data.aiEvaluation.split} split · seed ${data.aiEvaluation.dataset_seed} · ${new Date(data.aiEvaluation.timestamp).toLocaleString()})`
                  : 'AI Service offline evaluation endpoint is currently unavailable'
              }
            >
              <div className="panel-body">
                <form className="eval-controls-form" onSubmit={(e) => void runEvaluation(e)}>
                  <label htmlFor="eval-split">
                    Split
                    <select
                      id="eval-split"
                      onChange={(e) => setSplit(e.target.value as 'test' | 'val')}
                      value={split}
                    >
                      <option value="test">Test set</option>
                      <option value="val">Validation set</option>
                    </select>
                  </label>
                  <label htmlFor="eval-seed">
                    Dataset seed
                    <input
                      id="eval-seed"
                      max={99999}
                      min={0}
                      onChange={(e) => setSeed(e.target.value)}
                      type="number"
                      value={seed}
                    />
                  </label>
                  <button className="secondary-button" disabled={isEvaluating} type="submit">
                    {isEvaluating ? 'Running evaluation…' : 'Run Fresh Evaluation'}
                  </button>
                </form>
              </div>

              {evaluationRows.length > 0 ? (
                <div aria-labelledby="eval-table-caption" className="table-scroll" role="region" tabIndex={0}>
                  <table className="data-table">
                    <caption className="visually-hidden" id="eval-table-caption">
                      AI model offline evaluation metrics
                    </caption>
                    <thead>
                      <tr>
                        <th scope="col">Model / Pipeline</th>
                        <th scope="col">Samples (+ / -)</th>
                        <th scope="col">Precision</th>
                        <th scope="col">Recall</th>
                        <th scope="col">F1</th>
                        <th scope="col">ROC-AUC</th>
                        <th scope="col">PR-AUC</th>
                        <th scope="col">Brier</th>
                        <th scope="col">FPR</th>
                        <th scope="col">Latency (p50 / p95)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {evaluationRows.map(([key, metrics]) => (
                        <tr key={key}>
                          <td>
                            <strong>{metrics.model_name}</strong>
                            <span className="table-secondary">{metrics.notes ?? key}</span>
                          </td>
                          <td>{metrics.sample_count} ({metrics.positive_count} / {metrics.negative_count})</td>
                          <td>{formatPercent(metrics.precision)}</td>
                          <td>{formatPercent(metrics.recall)}</td>
                          <td>{formatPercent(metrics.f1)}</td>
                          <td>{metrics.roc_auc != null ? metrics.roc_auc.toFixed(4) : 'N/A'}</td>
                          <td>{metrics.pr_auc != null ? metrics.pr_auc.toFixed(4) : 'N/A'}</td>
                          <td>{metrics.brier_score != null ? metrics.brier_score.toFixed(4) : 'N/A'}</td>
                          <td>{formatPercent(metrics.false_positive_rate)}</td>
                          <td>{formatMs(metrics.latency_p50_ms)} / {formatMs(metrics.latency_p95_ms)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="panel-body">
                  <p className="state-description">Start the Python AI service on port 8001 and click “Run Fresh Evaluation” to view benchmark metrics.</p>
                </div>
              )}
            </Panel>
          </div>

          {(depthAblationRows.length > 0 || levelAblationRows.length > 0) && (
            <div className="analytics-grid section-spacer">
              {depthAblationRows.length > 0 && (
                <Panel
                  title="GNN hop-depth ablation"
                  subtitle="MultiLevelPyGGNN evaluated at 1, 2, 3, and 4 message-passing layers on the same data & seed"
                >
                  <div aria-labelledby="depth-ablation-caption" className="table-scroll" role="region" tabIndex={0}>
                    <table className="data-table">
                      <caption className="visually-hidden" id="depth-ablation-caption">
                        GNN hop-depth ablation metrics
                      </caption>
                      <thead>
                        <tr>
                          <th scope="col">Layers</th>
                          <th scope="col">Precision</th>
                          <th scope="col">Recall</th>
                          <th scope="col">F1</th>
                          <th scope="col">ROC-AUC</th>
                          <th scope="col">PR-AUC</th>
                          <th scope="col">Brier</th>
                        </tr>
                      </thead>
                      <tbody>
                        {depthAblationRows.map((row) => (
                          <tr key={row.num_layers}>
                            <td><strong>{row.num_layers}-hop</strong></td>
                            <td>{formatPercent(row.precision)}</td>
                            <td>{formatPercent(row.recall)}</td>
                            <td>{formatPercent(row.f1)}</td>
                            <td>{row.roc_auc.toFixed(4)}</td>
                            <td>{row.pr_auc.toFixed(4)}</td>
                            <td>{row.brier_score.toFixed(4)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </Panel>
              )}

              {levelAblationRows.length > 0 && (
                <Panel
                  title="GNN hierarchical level ablation"
                  subtitle="Contribution of Level 1 (node), Level 2 (edge), and Level 3 (3-hop subgraph pooling)"
                >
                  <div aria-labelledby="level-ablation-caption" className="table-scroll" role="region" tabIndex={0}>
                    <table className="data-table">
                      <caption className="visually-hidden" id="level-ablation-caption">
                        GNN level ablation metrics
                      </caption>
                      <thead>
                        <tr>
                          <th scope="col">Hierarchy</th>
                          <th scope="col">Precision</th>
                          <th scope="col">Recall</th>
                          <th scope="col">F1</th>
                          <th scope="col">ROC-AUC</th>
                          <th scope="col">PR-AUC</th>
                          <th scope="col">Brier</th>
                        </tr>
                      </thead>
                      <tbody>
                        {levelAblationRows.map((row) => (
                          <tr key={row.level_config}>
                            <td><strong>{row.level_config}</strong></td>
                            <td>{formatPercent(row.precision)}</td>
                            <td>{formatPercent(row.recall)}</td>
                            <td>{formatPercent(row.f1)}</td>
                            <td>{row.roc_auc.toFixed(4)}</td>
                            <td>{row.pr_auc.toFixed(4)}</td>
                            <td>{row.brier_score.toFixed(4)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </Panel>
              )}
            </div>
          )}

          {perPatternRows.length > 0 && (
            <div className="section-spacer">
              <Panel
                title="Per-pattern recall & normal false-positive rate"
                subtitle="Recall across all 6 planted money-muling scenarios and false-positive rate on legitimate transfers"
              >
                <div aria-labelledby="pattern-recall-caption" className="table-scroll" role="region" tabIndex={0}>
                  <table className="data-table">
                    <caption className="visually-hidden" id="pattern-recall-caption">
                      Per-pattern recall comparison table
                    </caption>
                    <thead>
                      <tr>
                        <th scope="col">Configuration</th>
                        <th scope="col">Cycle</th>
                        <th scope="col">Fan-In</th>
                        <th scope="col">Fan-Out</th>
                        <th scope="col">Layered Chain</th>
                        <th scope="col">Pass-Through</th>
                        <th scope="col">Mixed</th>
                        <th scope="col">Normal FPR</th>
                      </tr>
                    </thead>
                    <tbody>
                      {perPatternRows.map(([cfgName, stats]) => (
                        <tr key={cfgName}>
                          <td><strong>{cfgName}</strong></td>
                          <td>{formatPercent(stats.cycle)}</td>
                          <td>{formatPercent(stats.fan_in)}</td>
                          <td>{formatPercent(stats.fan_out)}</td>
                          <td>{formatPercent(stats.layered_chain)}</td>
                          <td>{formatPercent(stats.rapid_pass_through)}</td>
                          <td>{formatPercent(stats.mixed)}</td>
                          <td>{formatPercent(stats.normal_fpr)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Panel>
            </div>
          )}
        </>
      )}
    </>
  )
}
