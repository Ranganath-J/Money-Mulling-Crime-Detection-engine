import fs from 'node:fs';
import path from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { assessTransaction } from '../src/services/ai-client.js';
import { analyzeGraph, type ScoredCsvTransaction } from '../src/services/csv-analysis.js';
import { fetchMultiHopSubgraph, type SubgraphHistoryRow } from '../src/services/subgraph-retriever.js';

type ParityCase = {
  name: string;
  transactions: Array<{
    id: string;
    senderAccountId: string;
    receiverAccountId: string;
    amount: number;
    timestamp: string;
  }>;
  expectedPatterns: string[];
};

const neutralAssessment = {
  status: 'unavailable' as const,
  finalScore: null,
  category: null,
  componentScores: {},
  graphFindings: [],
  reasons: [],
  modelVersion: null
};

afterEach(() => vi.restoreAllMocks());

describe('Rule parity, 3-hop subgraph retrieval, and live rule integration', () => {
  it('matches Python NetworkX rule parity vectors (4-node cycle, 5-hop chain, fan-in, negatives)', () => {
    const fixturePath = path.resolve(
      process.cwd(),
      '..',
      'ai-service',
      'tests',
      'fixtures',
      'rule_parity_cases.json'
    );
    const { cases } = JSON.parse(fs.readFileSync(fixturePath, 'utf-8')) as { cases: ParityCase[] };

    for (const testCase of cases) {
      const scored: ScoredCsvTransaction[] = testCase.transactions.map((tx, index) => ({
        rowNumber: index + 2,
        id: tx.id,
        senderAccountId: tx.senderAccountId,
        receiverAccountId: tx.receiverAccountId,
        amount: tx.amount,
        timestamp: tx.timestamp,
        storageTimestamp: tx.timestamp,
        sourceTimestamp: tx.timestamp,
        assessment: neutralAssessment
      }));
      const result = analyzeGraph(scored);
      const uniquePatterns = [...new Set(result.patterns.map((p) => p.pattern))].sort();
      expect(uniquePatterns, `Case ${testCase.name}`).toEqual([...testCase.expectedPatterns].sort());
    }
  });

  it('performs iterative 3-hop SQL retrieval and logs truncation warnings when capped', async () => {
    // 5-hop planted ledger: A0 -> A1 -> A2 -> A3 -> A4 -> A5
    // Candidate tx is A0 -> A1 at T+5h. From seed [A0, A1]:
    //   Hop 1 sees A1 -> A2
    //   Hop 2 sees A2 -> A3
    //   Hop 3 sees A3 -> A4
    const ledger: SubgraphHistoryRow[] = [
      { id: 'H1', sender_account_id: 'A1', receiver_account_id: 'A2', amount: 1000, occurred_at: '2026-06-10T01:00:00.000Z', channel: 'online' },
      { id: 'H2', sender_account_id: 'A2', receiver_account_id: 'A3', amount: 980, occurred_at: '2026-06-10T02:00:00.000Z', channel: 'mobile' },
      { id: 'H3', sender_account_id: 'A3', receiver_account_id: 'A4', amount: 960, occurred_at: '2026-06-10T03:00:00.000Z', channel: 'wire' },
      { id: 'H4', sender_account_id: 'A4', receiver_account_id: 'A5', amount: 940, occurred_at: '2026-06-10T04:00:00.000Z', channel: 'wire' }
    ];

    const queriedFrontiers: string[][] = [];
    const mockDb = {
      query: vi.fn(async (_sql: string, params?: unknown[]) => {
        const frontier = (params?.[0] as string[]) ?? [];
        const excluded = new Set((params?.[3] as string[]) ?? []);
        queriedFrontiers.push(frontier);
        const frontierSet = new Set(frontier);
        const matches = ledger.filter(
          (row) =>
            !excluded.has(row.id)
            && (frontierSet.has(row.sender_account_id) || frontierSet.has(row.receiver_account_id))
        );
        return { rows: matches };
      })
    };

    const res = await fetchMultiHopSubgraph(mockDb as never, ['A0', 'A1'], '2026-06-10T05:00:00.000Z', {
      hops: 3,
      perHopEdgeLimit: 100
    });

    expect(res.hopsQueried).toBe(3);
    expect(queriedFrontiers).toHaveLength(3);
    expect(queriedFrontiers[0]).toEqual(['A0', 'A1']);
    expect(queriedFrontiers[1]).toEqual(['A2']);
    expect(queriedFrontiers[2]).toEqual(['A3']);
    expect(res.rows.map((r) => r.id).sort()).toEqual(['H1', 'H2', 'H3']);
    expect(res.truncated).toBe(false);

    // Check truncation logging when per-hop limit hits
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    const capped = await fetchMultiHopSubgraph(mockDb as never, ['A0', 'A1'], '2026-06-10T05:00:00.000Z', {
      hops: 3,
      perHopEdgeLimit: 1
    });
    expect(capped.truncated).toBe(true);
    expect(capped.truncationReasons.length).toBeGreaterThan(0);
    expect(warnSpy).toHaveBeenCalled();
  });

  it('sends separate in_degree/out_degree to GNN and surfaces live rule findings for cycles', async () => {
    const gnnRequests: Array<{ nodes: Array<{ id: string; in_degree: number; out_degree: number; degree: number }>; edges: unknown[] }> = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith('/predict/gnn')) {
        gnnRequests.push(JSON.parse(String(init?.body)));
        return new Response(JSON.stringify({ status: 'available', score: 65, model_version: '1.0.0', detected_topologies: [], reasons: [] }), {
          status: 200,
          headers: { 'content-type': 'application/json' }
        });
      }
      if (url.endsWith('/predict/anomaly')) {
        return new Response(JSON.stringify({ status: 'insufficient_history', score: null, model_version: '2.0.0', reasons: [] }), {
          status: 200,
          headers: { 'content-type': 'application/json' }
        });
      }
      return new Response(JSON.stringify({ status: 'available', score: 45, model_version: '2.0.0', reasons: [] }), {
        status: 200,
        headers: { 'content-type': 'application/json' }
      });
    });

    // 4-node cycle completed by candidate tx D -> A
    const cycleHistory: SubgraphHistoryRow[] = [
      { id: 'T1', sender_account_id: 'ACC_A', receiver_account_id: 'ACC_B', amount: 3000, occurred_at: '2026-06-11T01:00:00.000Z', channel: 'online' },
      { id: 'T2', sender_account_id: 'ACC_B', receiver_account_id: 'ACC_C', amount: 2950, occurred_at: '2026-06-11T02:00:00.000Z', channel: 'online' },
      { id: 'T3', sender_account_id: 'ACC_C', receiver_account_id: 'ACC_D', amount: 2900, occurred_at: '2026-06-11T03:00:00.000Z', channel: 'mobile' }
    ];
    const candidateTx = {
      id: 'T4',
      senderAccountId: 'ACC_D',
      receiverAccountId: 'ACC_A',
      amount: 2880,
      currency: 'USD',
      channel: 'wire',
      timestamp: '2026-06-11T04:00:00.000Z'
    };

    const { assessment } = await assessTransaction(candidateTx, [], cycleHistory);
    expect(gnnRequests).toHaveLength(1);
    expect(gnnRequests[0]!.edges).toHaveLength(4);
    const nodeA = gnnRequests[0]!.nodes.find((n) => n.id === 'ACC_A');
    expect(nodeA).toMatchObject({ in_degree: 1, out_degree: 1, degree: 2 });
    expect(assessment.graphFindings).toContain('cycle');
    expect(assessment.graphFindings).toContain('rapid-pass-through');
    expect(assessment.reasons.some((r) => r.includes('Circular routing'))).toBe(true);
  });
});
