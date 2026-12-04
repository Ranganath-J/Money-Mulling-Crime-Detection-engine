import request from 'supertest';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { createApp } from '../src/app.js';
import { generateAnalysisPdfReport, generateCasePdfReport } from '../src/services/pdf-report.js';

const mocks = vi.hoisted(() => ({
  databaseQuery: vi.fn(),
  clientQuery: vi.fn(),
  getAiHealth: vi.fn(),
}));

vi.mock('../src/config/database.js', () => ({
  pool: {
    query: mocks.databaseQuery,
    connect: vi.fn(async () => ({
      query: mocks.clientQuery,
      release: vi.fn(),
    })),
  },
  checkDatabase: vi.fn(async () => ({ ok: true })),
}));

vi.mock('../src/services/ai-client.js', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../src/services/ai-client.js')>();
  return {
    ...actual,
    getAiHealth: mocks.getAiHealth,
  };
});

const app = createApp();

beforeEach(() => {
  mocks.databaseQuery.mockReset().mockResolvedValue({ rows: [] });
  mocks.clientQuery.mockReset().mockResolvedValue({ rows: [] });
  mocks.getAiHealth.mockReset().mockResolvedValue({ status: 'ok', models: {} });
});

afterEach(() => vi.restoreAllMocks());

describe('PDF report generation', () => {
  it('generates a valid PDF document for a network analysis with linked investigated cases', async () => {
    const buffer = await generateAnalysisPdfReport({
      analysisId: '11111111-1111-1111-1111-111111111111',
      fileName: 'sample1.csv',
      createdAt: '2026-10-14T07:30:55.992Z',
      result: {
        schemaVersion: '1.0.0',
        analysisId: '11111111-1111-1111-1111-111111111111',
        status: 'succeeded',
        fileName: 'sample1.csv',
        summary: {
          totalRows: 10,
          acceptedRows: 10,
          rejectedRows: 0,
          nodeCount: 3,
          edgeCount: 2,
          patternCounts: { cycle: 1, 'fan-in': 0, 'fan-out': 0, 'layered-chain': 0, 'rapid-pass-through': 1, 'high-velocity': 0 },
          scoredTransactionCount: 2,
          unscoredTransactionCount: 0,
        },
        graph: {
          nodes: [],
          edges: [
            {
              id: 'TX-1',
              source: 'ACC_1',
              target: 'ACC_2',
              transactionId: 'TX-1',
              amount: 12000,
              timestamp: '2026-10-14T07:00:00Z',
              sourceTimestamp: '2026-10-14 07:00:00',
              patternIds: ['PAT-1'],
              riskAssessment: {
                status: 'available',
                finalScore: 86.5,
                category: 'Investigation Alert',
                componentScores: { transaction_classifier: 92, anomaly_detector: 45, gnn_detector: 100 },
                graphFindings: ['cycle'],
                reasons: ['High edge probability of money muling flow'],
                modelVersion: '1.0.0',
              },
            },
          ],
        },
        patterns: [
          {
            id: 'PAT-1',
            pattern: 'cycle',
            severity: 'high',
            description: '3-account circular loop detected',
            accountIds: ['ACC_1', 'ACC_2', 'ACC_3'],
            edgeIds: ['TX-1'],
          },
        ],
        accounts: [
          {
            id: 'ACC_1',
            inDegree: 1,
            outDegree: 1,
            transactionCount: 2,
            incomingAmount: 11800,
            outgoingAmount: 12000,
            patternCount: 1,
            riskScore: 86.5,
            componentScores: { transaction_classifier: 92, anomaly_detector: 45, gnn_detector: 100 },
          },
        ],
        validationErrors: [],
      },
      cases: [
        {
          id: 'CASE-ABCD1234',
          title: 'Circular Mule Ring · ACC_1',
          status: 'escalated',
          priority: 'Investigation Alert',
          riskScore: 86.5,
          analysisId: '11111111-1111-1111-1111-111111111111',
          accountIds: ['ACC_1', 'ACC_2', 'ACC_3'],
          transactionIds: ['TX-1'],
          findings: ['[cycle] 3-account circular loop detected'],
          summary: 'Verified rapid circular transfer behavior.',
          analystVerdict: 'confirmed_muling',
          createdAt: '2026-10-14T08:00:00Z',
          updatedAt: '2026-10-14T09:00:00Z',
          notes: [
            {
              id: 'note-1',
              caseId: 'CASE-ABCD1234',
              author: 'Lead Investigator',
              note: 'Confirmed pass-through velocity matches mule ring profile.',
              createdAt: '2026-10-14T09:00:00Z',
            },
          ],
        },
      ],
    });

    expect(buffer.subarray(0, 5).toString('ascii')).toBe('%PDF-');
    expect(buffer.length).toBeGreaterThan(1500);
  });

  it('generates a valid PDF document for an individual investigation case', async () => {
    const buffer = await generateCasePdfReport({
      investigationCase: {
        id: 'CASE-99887766',
        title: 'High-Risk Transfer Cluster',
        status: 'in_review',
        priority: 'Investigation Alert',
        riskScore: 83.4,
        analysisId: null,
        accountIds: ['ramesh', 'suresh'],
        transactionIds: ['TX-99'],
        findings: ['High edge probability of money muling flow'],
        summary: 'Single large mobile transfer flagged by GNN and classifier.',
        analystVerdict: 'pending',
        createdAt: '2026-10-14T08:00:00Z',
        updatedAt: '2026-10-14T08:30:00Z',
      },
      transactions: [
        {
          id: 'TX-99',
          senderAccountId: 'ramesh',
          receiverAccountId: 'suresh',
          amount: 50000,
          currency: 'USD',
          timestamp: '2026-10-13T18:03:02Z',
          channel: 'mobile',
          riskAssessment: {
            status: 'available',
            finalScore: 83.4,
            category: 'Investigation Alert',
            componentScores: { transaction_classifier: 96, anomaly_detector: 25, gnn_detector: 100 },
            graphFindings: [],
            reasons: ['High edge probability of money muling flow'],
            modelVersion: '1.0.0',
          },
        },
      ],
      analysis: null,
      notes: [],
    });

    expect(buffer.subarray(0, 5).toString('ascii')).toBe('%PDF-');
    expect(buffer.length).toBeGreaterThan(1200);
  });

  it('does not append a blank page to a short case report', async () => {
    const buffer = await generateCasePdfReport({
      investigationCase: {
        id: 'CASE-SHORT',
        title: 'Short report',
        status: 'open',
        priority: 'Monitor',
        riskScore: 10,
        analysisId: null,
        accountIds: [],
        transactionIds: [],
        findings: [],
        summary: '',
        analystVerdict: 'pending',
        createdAt: '2026-10-14T08:00:00Z',
        updatedAt: '2026-10-14T08:00:00Z',
      },
      transactions: [],
      analysis: null,
      notes: [],
    });

    const pageCount = Number(buffer.toString('latin1').match(/\/Count\s+(\d+)/)?.[1]);
    expect(pageCount).toBe(1);
  });
});

describe('Investigation cases, analytics, and analysis PDF routes', () => {
  it('lists investigation cases and counts', async () => {
    mocks.databaseQuery
      .mockResolvedValueOnce({
        rows: [
          {
            id: 'CASE-1',
            title: 'Test Case',
            status: 'open',
            priority: 'Investigation Alert',
            risk_score: '85.00',
            analysis_id: null,
            account_ids: ['ACC_1'],
            transaction_ids: ['TX_1'],
            findings: ['cycle'],
            summary: 'Flagged cycle',
            analyst_verdict: 'pending',
            created_at: '2026-10-14T00:00:00Z',
            updated_at: '2026-10-14T00:00:00Z',
            note_count: 1,
            analysis_file_name: null,
          },
        ],
      })
      .mockResolvedValueOnce({
        rows: [{ total: 1, open: 1, in_review: 0, escalated: 0, closed_confirmed: 0, closed_false_positive: 0 }],
      });

    const response = await request(app).get('/api/cases');
    expect(response.status).toBe(200);
    expect(response.body.cases).toHaveLength(1);
    expect(response.body.cases[0].id).toBe('CASE-1');
    expect(response.body.counts.total).toBe(1);
  });

  it('exports an analysis report as PDF with linked cases', async () => {
    mocks.databaseQuery
      .mockResolvedValueOnce({
        rows: [
          {
            id: '11111111-1111-1111-1111-111111111111',
            file_name: 'sample1.csv',
            status: 'succeeded',
            created_at: '2026-10-14T07:30:55.992Z',
            result: {
              schemaVersion: '1.0.0',
              analysisId: '11111111-1111-1111-1111-111111111111',
              status: 'succeeded',
              fileName: 'sample1.csv',
              summary: {
                totalRows: 1,
                acceptedRows: 1,
                rejectedRows: 0,
                nodeCount: 2,
                edgeCount: 1,
                patternCounts: { cycle: 0, 'fan-in': 0, 'fan-out': 0, 'layered-chain': 0, 'rapid-pass-through': 0, 'high-velocity': 0 },
                scoredTransactionCount: 1,
                unscoredTransactionCount: 0,
              },
              graph: { nodes: [{ id: 'A' }, { id: 'B' }], edges: [] },
              patterns: [],
              accounts: [],
              validationErrors: [],
            },
          },
        ],
      })
      .mockResolvedValueOnce({ rows: [] });

    const response = await request(app).get('/api/analysis/11111111-1111-1111-1111-111111111111/export/pdf');
    expect(response.status).toBe(200);
    expect(response.headers['content-type']).toContain('application/pdf');
    expect(response.headers['content-disposition']).toContain('.pdf');
    expect(Buffer.from(response.body).subarray(0, 5).toString('ascii')).toBe('%PDF-');
  });

  it('returns aggregated analytics payload cleanly', async () => {
    mocks.databaseQuery
      .mockResolvedValueOnce({
        rows: [{
          total_transactions: 10,
          total_volume: '50000',
          avg_risk_score: '65.5',
          monitor_count: 2,
          review_count: 3,
          alert_count: 5,
          unscored_count: 0,
        }],
      })
      .mockResolvedValueOnce({ rows: [{ bucket: '75–89', count: 5 }] })
      .mockResolvedValueOnce({ rows: [{ channel: 'online', count: 10, total_amount: '50000', avg_risk_score: '65.5', alert_count: 5 }] })
      .mockResolvedValueOnce({ rows: [{ day: '2026-10-13', count: 10, alert_count: 5, review_count: 3, monitor_count: 2, total_amount: '50000', avg_risk_score: '65.5' }] })
      .mockResolvedValueOnce({ rows: [{ tx_count: 10, tx_avg: '70.0', anom_count: 10, anom_avg: '40.0', gnn_count: 10, gnn_avg: '80.0' }] })
      .mockResolvedValueOnce({ rows: [{ status: 'succeeded', summary: { patternCounts: { cycle: 2 } } }] })
      .mockResolvedValueOnce({ rows: [{ status: 'open', priority: 'Investigation Alert' }] });

    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(JSON.stringify({
        status: 'completed',
        timestamp: '2026-11-26T00:00:00Z',
        dataset_seed: 42,
        split: 'test',
        feature_schema_version: '1.0.0',
        models_evaluated: {},
      }), { status: 200, headers: { 'content-type': 'application/json' } })
    );

    const response = await request(app).get('/api/analytics');
    expect(response.status).toBe(200);
    expect(response.body.overview.totalTransactions).toBe(10);
    expect(response.body.overview.alertCount).toBe(5);
    expect(response.body.patternBreakdown.cycle).toBe(2);
    expect(response.body.caseMetrics.open).toBe(1);
  });
});

