import { Router } from 'express';
import { z } from 'zod';
import { pool } from '../config/database.js';
import { env } from '../config/env.js';
import { getAiHealth } from '../services/ai-client.js';

export const analyticsRouter = Router();

type EvaluationModelMetrics = {
  model_name: string;
  model_version: string;
  status: string;
  sample_count: number;
  positive_count: number;
  negative_count: number;
  precision: number | null;
  recall: number | null;
  f1: number | null;
  roc_auc: number | null;
  pr_auc: number | null;
  false_positive_rate: number | null;
  brier_score?: number | null;
  ece?: number | null;
  latency_p50_ms: number | null;
  latency_p95_ms: number | null;
  notes?: string | null;
};

type EvaluationReport = {
  status: string;
  timestamp: string;
  dataset_seed: number;
  split: string;
  feature_schema_version: string;
  models_evaluated: Record<string, EvaluationModelMetrics>;
  comparison_summary?: Record<string, unknown>;
};

let cachedEvaluation: { key: string; fetchedAt: number; report: EvaluationReport } | null = null;
const EVALUATION_TTL_MS = 5 * 60 * 1000;

async function fetchAiEvaluation(datasetSeed = 42, split = 'test', forceRefresh = false): Promise<EvaluationReport | null> {
  const key = `${datasetSeed}:${split}`;
  if (!forceRefresh && cachedEvaluation && cachedEvaluation.key === key && Date.now() - cachedEvaluation.fetchedAt < EVALUATION_TTL_MS) {
    return cachedEvaluation.report;
  }

  try {
    const response = await fetch(`${env.AI_SERVICE_URL.replace(/\/+$/, '')}/evaluate`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', accept: 'application/json' },
      body: JSON.stringify({ dataset_seed: datasetSeed, split }),
      signal: AbortSignal.timeout(120000),
    });
    if (!response.ok) return null;
    const report = (await response.json()) as EvaluationReport;
    cachedEvaluation = { key, fetchedAt: Date.now(), report };
    return report;
  } catch {
    return null;
  }
}

analyticsRouter.get('/analytics', async (_request, response, next) => {
  if (!pool) {
    response.status(503).json({ error: { code: 'DATABASE_UNAVAILABLE', message: 'DATABASE_URL is not configured' } });
    return;
  }

  try {
    const [
      overviewResult,
      bucketsResult,
      channelResult,
      dailyResult,
      modelTelemetryResult,
      analysesResult,
      casesResult,
      aiHealth,
      aiEvaluation,
    ] = await Promise.all([
      pool.query<{
        total_transactions: number;
        total_volume: string;
        avg_risk_score: string | null;
        monitor_count: number;
        review_count: number;
        alert_count: number;
        unscored_count: number;
      }>(`
        SELECT
          COUNT(*)::int AS total_transactions,
          COALESCE(SUM(amount), 0)::text AS total_volume,
          ROUND(AVG((risk_assessment->>'finalScore')::numeric) FILTER (WHERE risk_assessment->>'finalScore' IS NOT NULL), 2)::text AS avg_risk_score,
          COUNT(*) FILTER (WHERE risk_assessment->>'category' = 'Monitor')::int AS monitor_count,
          COUNT(*) FILTER (WHERE risk_assessment->>'category' = 'Review')::int AS review_count,
          COUNT(*) FILTER (WHERE risk_assessment->>'category' = 'Investigation Alert')::int AS alert_count,
          COUNT(*) FILTER (WHERE risk_assessment->>'finalScore' IS NULL)::int AS unscored_count
        FROM transactions
      `),
      pool.query<{ bucket: string; count: number }>(`
        SELECT bucket, COUNT(*)::int AS count
        FROM (
          SELECT CASE
            WHEN (risk_assessment->>'finalScore')::numeric < 20 THEN '0–19'
            WHEN (risk_assessment->>'finalScore')::numeric < 40 THEN '20–39'
            WHEN (risk_assessment->>'finalScore')::numeric < 60 THEN '40–59'
            WHEN (risk_assessment->>'finalScore')::numeric < 75 THEN '60–74'
            WHEN (risk_assessment->>'finalScore')::numeric < 90 THEN '75–89'
            ELSE '90–100'
          END AS bucket
          FROM transactions
          WHERE risk_assessment->>'finalScore' IS NOT NULL
        ) AS scored
        GROUP BY bucket
      `),
      pool.query<{
        channel: string;
        count: number;
        total_amount: string;
        avg_risk_score: string | null;
        alert_count: number;
      }>(`
        SELECT
          channel,
          COUNT(*)::int AS count,
          COALESCE(SUM(amount), 0)::text AS total_amount,
          ROUND(AVG((risk_assessment->>'finalScore')::numeric) FILTER (WHERE risk_assessment->>'finalScore' IS NOT NULL), 1)::text AS avg_risk_score,
          COUNT(*) FILTER (WHERE risk_assessment->>'category' = 'Investigation Alert')::int AS alert_count
        FROM transactions
        GROUP BY channel
        ORDER BY count DESC, channel ASC
      `),
      pool.query<{
        day: string;
        count: number;
        alert_count: number;
        review_count: number;
        monitor_count: number;
        total_amount: string;
        avg_risk_score: string | null;
      }>(`
        SELECT
          TO_CHAR(occurred_at AT TIME ZONE 'UTC', 'YYYY-MM-DD') AS day,
          COUNT(*)::int AS count,
          COUNT(*) FILTER (WHERE risk_assessment->>'category' = 'Investigation Alert')::int AS alert_count,
          COUNT(*) FILTER (WHERE risk_assessment->>'category' = 'Review')::int AS review_count,
          COUNT(*) FILTER (WHERE risk_assessment->>'category' = 'Monitor')::int AS monitor_count,
          COALESCE(SUM(amount), 0)::text AS total_amount,
          ROUND(AVG((risk_assessment->>'finalScore')::numeric) FILTER (WHERE risk_assessment->>'finalScore' IS NOT NULL), 1)::text AS avg_risk_score
        FROM transactions
        GROUP BY day
        ORDER BY day DESC
        LIMIT 30
      `),
      pool.query<{
        tx_count: number;
        tx_avg: string | null;
        anom_count: number;
        anom_avg: string | null;
        gnn_count: number;
        gnn_avg: string | null;
      }>(`
        SELECT
          COUNT(*) FILTER (WHERE (risk_assessment->'componentScores'->>'transaction_classifier') IS NOT NULL)::int AS tx_count,
          ROUND(AVG((risk_assessment->'componentScores'->>'transaction_classifier')::numeric), 1)::text AS tx_avg,
          COUNT(*) FILTER (WHERE (risk_assessment->'componentScores'->>'anomaly_detector') IS NOT NULL)::int AS anom_count,
          ROUND(AVG((risk_assessment->'componentScores'->>'anomaly_detector')::numeric), 1)::text AS anom_avg,
          COUNT(*) FILTER (WHERE (risk_assessment->'componentScores'->>'gnn_detector') IS NOT NULL)::int AS gnn_count,
          ROUND(AVG((risk_assessment->'componentScores'->>'gnn_detector')::numeric), 1)::text AS gnn_avg
        FROM transactions
      `),
      pool.query<{ status: string; summary: { patternCounts?: Record<string, number> } | null }>(`
        SELECT status, result->'summary' AS summary
        FROM transaction_analyses
      `),
      pool.query<{ status: string; priority: string }>(`
        SELECT status, priority
        FROM investigation_cases
      `),
      getAiHealth(),
      fetchAiEvaluation(42, 'test', false),
    ]);

    const overviewRow = overviewResult.rows[0]!;
    const bucketOrder = ['0–19', '20–39', '40–59', '60–74', '75–89', '90–100'];
    const bucketMap = new Map(bucketsResult.rows.map((row) => [row.bucket, row.count]));
    const scoreDistribution = bucketOrder.map((range) => ({
      range,
      count: bucketMap.get(range) ?? 0,
    }));

    const patternTotals: Record<string, number> = {
      cycle: 0,
      'fan-in': 0,
      'fan-out': 0,
      'layered-chain': 0,
      'rapid-pass-through': 0,
      'high-velocity': 0,
    };
    let succeededAnalyses = 0;
    for (const analysisRow of analysesResult.rows) {
      if (analysisRow.status === 'succeeded') {
        succeededAnalyses += 1;
        const counts = analysisRow.summary?.patternCounts ?? {};
        for (const key of Object.keys(patternTotals)) {
          patternTotals[key] = (patternTotals[key] ?? 0) + Number(counts[key] ?? 0);
        }
      }
    }

    const caseStatusCounts: Record<string, number> = {
      open: 0,
      in_review: 0,
      escalated: 0,
      closed_confirmed: 0,
      closed_false_positive: 0,
    };
    for (const c of casesResult.rows) {
      caseStatusCounts[c.status] = (caseStatusCounts[c.status] ?? 0) + 1;
    }

    const telemetry = modelTelemetryResult.rows[0]!;
    const totalTx = overviewRow.total_transactions;

    response.json({
      overview: {
        totalTransactions: totalTx,
        totalVolume: Number(overviewRow.total_volume),
        avgRiskScore: overviewRow.avg_risk_score == null ? null : Number(overviewRow.avg_risk_score),
        monitorCount: overviewRow.monitor_count,
        reviewCount: overviewRow.review_count,
        alertCount: overviewRow.alert_count,
        unscoredCount: overviewRow.unscored_count,
        totalAnalyses: analysesResult.rows.length,
        succeededAnalyses,
        totalCases: casesResult.rows.length,
        openCases: (caseStatusCounts.open ?? 0) + (caseStatusCounts.in_review ?? 0) + (caseStatusCounts.escalated ?? 0),
        confirmedCases: caseStatusCounts.closed_confirmed ?? 0,
      },
      scoreDistribution,
      channelBreakdown: channelResult.rows.map((row) => ({
        channel: row.channel,
        count: row.count,
        totalAmount: Number(row.total_amount),
        avgRiskScore: row.avg_risk_score == null ? null : Number(row.avg_risk_score),
        alertCount: row.alert_count,
      })),
      dailyVolume: [...dailyResult.rows].reverse().map((row) => ({
        date: row.day,
        count: row.count,
        alertCount: row.alert_count,
        reviewCount: row.review_count,
        monitorCount: row.monitor_count,
        totalAmount: Number(row.total_amount),
        avgRiskScore: row.avg_risk_score == null ? null : Number(row.avg_risk_score),
      })),
      modelTelemetry: [
        {
          id: 'transaction_classifier',
          label: 'Transaction Classifier (40%)',
          scoredCount: telemetry.tx_count,
          availabilityRate: totalTx > 0 ? Math.round((telemetry.tx_count / totalTx) * 1000) / 10 : 0,
          avgScore: telemetry.tx_avg == null ? null : Number(telemetry.tx_avg),
        },
        {
          id: 'anomaly_detector',
          label: 'Behavioural Anomaly Detector (20%)',
          scoredCount: telemetry.anom_count,
          availabilityRate: totalTx > 0 ? Math.round((telemetry.anom_count / totalTx) * 1000) / 10 : 0,
          avgScore: telemetry.anom_avg == null ? null : Number(telemetry.anom_avg),
        },
        {
          id: 'gnn_detector',
          label: 'PyG Network GNN (40%)',
          scoredCount: telemetry.gnn_count,
          availabilityRate: totalTx > 0 ? Math.round((telemetry.gnn_count / totalTx) * 1000) / 10 : 0,
          avgScore: telemetry.gnn_avg == null ? null : Number(telemetry.gnn_avg),
        },
      ],
      patternBreakdown: patternTotals,
      caseMetrics: caseStatusCounts,
      aiHealth,
      aiEvaluation,
    });
  } catch (error) {
    next(error);
  }
});

const evaluateBodySchema = z.object({
  dataset_seed: z.coerce.number().int().min(0).max(99999).default(42),
  split: z.enum(['test', 'val']).default('test'),
});

analyticsRouter.post('/analytics/evaluate', async (request, response, next) => {
  const parsed = evaluateBodySchema.safeParse(request.body ?? {});
  if (!parsed.success) {
    response.status(400).json({
      error: {
        code: 'INVALID_EVALUATION_REQUEST',
        message: 'dataset_seed must be an integer and split must be "test" or "val".',
      },
    });
    return;
  }

  try {
    const report = await fetchAiEvaluation(parsed.data.dataset_seed, parsed.data.split, true);
    if (!report) {
      response.status(503).json({
        error: {
          code: 'AI_SERVICE_UNAVAILABLE',
          message: 'Could not reach the AI service evaluation endpoint.',
        },
      });
      return;
    }
    response.json({ aiEvaluation: report });
  } catch (error) {
    next(error);
  }
});

