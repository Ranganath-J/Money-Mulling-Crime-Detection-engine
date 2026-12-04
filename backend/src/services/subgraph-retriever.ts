export type SubgraphHistoryRow = {
  id: string;
  sender_account_id: string;
  receiver_account_id: string;
  amount: string | number;
  occurred_at: Date | string;
  channel: string;
};

export type QueryRunner = {
  query: <T extends Record<string, unknown> = SubgraphHistoryRow>(
    text: string,
    params?: unknown[]
  ) => Promise<{ rows: T[] }>;
};

export type SubgraphRetrievalOptions = {
  hops?: number;
  lookbackHours?: number | null;
  perHopEdgeLimit?: number;
  maxNeighborsPerHop?: number;
  maxTotalNodes?: number;
  maxTotalEdges?: number;
};

export type SubgraphRetrievalResult = {
  rows: SubgraphHistoryRow[];
  hopsQueried: number;
  nodeCount: number;
  edgeCount: number;
  truncated: boolean;
  truncationReasons: string[];
};

const DEFAULT_OPTIONS: Required<SubgraphRetrievalOptions> = {
  hops: 3,
  lookbackHours: 720, // 30-day lookback window
  perHopEdgeLimit: 600,
  maxNeighborsPerHop: 80,
  maxTotalNodes: 400,
  maxTotalEdges: 1500
};

function rowTimeMs(row: SubgraphHistoryRow): number {
  return row.occurred_at instanceof Date ? row.occurred_at.getTime() : Date.parse(String(row.occurred_at));
}

export async function fetchMultiHopSubgraph(
  db: QueryRunner,
  seedAccountIds: string[],
  targetTimestamp: string,
  options: SubgraphRetrievalOptions = {}
): Promise<SubgraphRetrievalResult> {
  const cfg = { ...DEFAULT_OPTIONS, ...options };
  const hops = Math.max(1, Math.min(5, cfg.hops));
  const visitedAccounts = new Set(seedAccountIds.map((id) => id.trim()).filter(Boolean));
  if (visitedAccounts.size === 0) {
    return { rows: [], hopsQueried: 0, nodeCount: 0, edgeCount: 0, truncated: false, truncationReasons: [] };
  }

  const targetMs = Date.parse(targetTimestamp);
  const lowerBoundIso =
    cfg.lookbackHours !== null && cfg.lookbackHours > 0 && Number.isFinite(targetMs)
      ? new Date(targetMs - cfg.lookbackHours * 3_600_000).toISOString()
      : null;

  let frontier = [...visitedAccounts].sort();
  const seenEdges = new Map<string, SubgraphHistoryRow>();
  let truncated = false;
  const truncationReasons: string[] = [];
  let hopsQueried = 0;

  for (let hop = 1; hop <= hops && frontier.length > 0; hop++) {
    hopsQueried = hop;
    const seenIds = [...seenEdges.keys()];
    const sql = lowerBoundIso
      ? `SELECT id, sender_account_id, receiver_account_id, amount, occurred_at, channel
         FROM transactions
         WHERE (sender_account_id = ANY($1::text[]) OR receiver_account_id = ANY($1::text[]))
           AND occurred_at < $2
           AND occurred_at >= $3
           AND NOT (id = ANY($4::text[]))
         ORDER BY occurred_at DESC
         LIMIT $5`
      : `SELECT id, sender_account_id, receiver_account_id, amount, occurred_at, channel
         FROM transactions
         WHERE (sender_account_id = ANY($1::text[]) OR receiver_account_id = ANY($1::text[]))
           AND occurred_at < $2
           AND NOT (id = ANY($3::text[]))
         ORDER BY occurred_at DESC
         LIMIT $4`;

    const params = lowerBoundIso
      ? [frontier, targetTimestamp, lowerBoundIso, seenIds, cfg.perHopEdgeLimit]
      : [frontier, targetTimestamp, seenIds, cfg.perHopEdgeLimit];

    const result = await db.query<SubgraphHistoryRow>(sql, params);
    if (result.rows.length >= cfg.perHopEdgeLimit) {
      truncated = true;
      truncationReasons.push(`per_hop_edge_limit_${cfg.perHopEdgeLimit}_hop_${hop}`);
    }

    const nextCandidates = new Set<string>();
    const sortedRows = [...result.rows].sort((a, b) => rowTimeMs(b) - rowTimeMs(a) || a.id.localeCompare(b.id));
    for (const row of sortedRows) {
      if (seenEdges.has(row.id)) continue;
      if (seenEdges.size >= cfg.maxTotalEdges) {
        truncated = true;
        truncationReasons.push(`max_total_edges_${cfg.maxTotalEdges}_hop_${hop}`);
        break;
      }
      seenEdges.set(row.id, row);
      if (!visitedAccounts.has(row.sender_account_id)) nextCandidates.add(row.sender_account_id);
      if (!visitedAccounts.has(row.receiver_account_id)) nextCandidates.add(row.receiver_account_id);
    }

    if (seenEdges.size >= cfg.maxTotalEdges) break;

    let nextFrontier = [...nextCandidates].sort();
    if (nextFrontier.length > cfg.maxNeighborsPerHop) {
      truncated = true;
      truncationReasons.push(`degree_cap_${cfg.maxNeighborsPerHop}_hop_${hop}`);
      nextFrontier = nextFrontier.slice(0, cfg.maxNeighborsPerHop);
    }
    const remainingNodeBudget = Math.max(0, cfg.maxTotalNodes - visitedAccounts.size);
    if (nextFrontier.length > remainingNodeBudget) {
      truncated = true;
      truncationReasons.push(`max_total_nodes_${cfg.maxTotalNodes}_hop_${hop}`);
      nextFrontier = nextFrontier.slice(0, remainingNodeBudget);
    }

    for (const acc of nextFrontier) visitedAccounts.add(acc);
    frontier = nextFrontier;
  }

  const finalRows = [...seenEdges.values()]
    .filter((row) => visitedAccounts.has(row.sender_account_id) && visitedAccounts.has(row.receiver_account_id))
    .sort((a, b) => rowTimeMs(b) - rowTimeMs(a) || a.id.localeCompare(b.id));

  if (truncated) {
    console.warn(
      JSON.stringify({
        service: 'subgraph-retriever',
        hopsQueried,
        seedAccountIds,
        nodeCount: visitedAccounts.size,
        edgeCount: finalRows.length,
        truncationReasons
      })
    );
  }

  return {
    rows: finalRows,
    hopsQueried,
    nodeCount: visitedAccounts.size,
    edgeCount: finalRows.length,
    truncated,
    truncationReasons
  };
}

export function extractKHopSubgraphFromRows(
  rowsByAccount: Map<string, SubgraphHistoryRow[]>,
  seedAccountIds: string[],
  targetTimestamp: string,
  excludeTransactionId?: string,
  options: SubgraphRetrievalOptions = {}
): SubgraphRetrievalResult {
  const cfg = { ...DEFAULT_OPTIONS, ...options };
  const hops = Math.max(1, Math.min(5, cfg.hops));
  const visitedAccounts = new Set(seedAccountIds.map((id) => id.trim()).filter(Boolean));
  const targetMs = Date.parse(targetTimestamp);
  const minMs =
    cfg.lookbackHours !== null && cfg.lookbackHours > 0 && Number.isFinite(targetMs)
      ? targetMs - cfg.lookbackHours * 3_600_000
      : null;

  let frontier = [...visitedAccounts].sort();
  const seenEdges = new Map<string, SubgraphHistoryRow>();
  let truncated = false;
  const truncationReasons: string[] = [];
  let hopsQueried = 0;

  for (let hop = 1; hop <= hops && frontier.length > 0; hop++) {
    hopsQueried = hop;
    const hopEdges: SubgraphHistoryRow[] = [];
    for (const acc of frontier) {
      for (const row of rowsByAccount.get(acc) ?? []) {
        if (excludeTransactionId && row.id === excludeTransactionId) continue;
        if (seenEdges.has(row.id)) continue;
        const ts = rowTimeMs(row);
        if (ts >= targetMs) continue;
        if (minMs !== null && ts < minMs) continue;
        hopEdges.push(row);
      }
    }
    hopEdges.sort((a, b) => rowTimeMs(b) - rowTimeMs(a) || a.id.localeCompare(b.id));
    if (hopEdges.length > cfg.perHopEdgeLimit) {
      truncated = true;
      truncationReasons.push(`per_hop_edge_limit_${cfg.perHopEdgeLimit}_hop_${hop}`);
      hopEdges.length = cfg.perHopEdgeLimit;
    }

    const nextCandidates = new Set<string>();
    for (const row of hopEdges) {
      if (seenEdges.has(row.id)) continue;
      if (seenEdges.size >= cfg.maxTotalEdges) {
        truncated = true;
        truncationReasons.push(`max_total_edges_${cfg.maxTotalEdges}_hop_${hop}`);
        break;
      }
      seenEdges.set(row.id, row);
      if (!visitedAccounts.has(row.sender_account_id)) nextCandidates.add(row.sender_account_id);
      if (!visitedAccounts.has(row.receiver_account_id)) nextCandidates.add(row.receiver_account_id);
    }

    if (seenEdges.size >= cfg.maxTotalEdges) break;

    let nextFrontier = [...nextCandidates].sort();
    if (nextFrontier.length > cfg.maxNeighborsPerHop) {
      truncated = true;
      truncationReasons.push(`degree_cap_${cfg.maxNeighborsPerHop}_hop_${hop}`);
      nextFrontier = nextFrontier.slice(0, cfg.maxNeighborsPerHop);
    }
    const remainingNodeBudget = Math.max(0, cfg.maxTotalNodes - visitedAccounts.size);
    if (nextFrontier.length > remainingNodeBudget) {
      truncated = true;
      truncationReasons.push(`max_total_nodes_${cfg.maxTotalNodes}_hop_${hop}`);
      nextFrontier = nextFrontier.slice(0, remainingNodeBudget);
    }
    for (const acc of nextFrontier) visitedAccounts.add(acc);
    frontier = nextFrontier;
  }

  const finalRows = [...seenEdges.values()]
    .filter((row) => visitedAccounts.has(row.sender_account_id) && visitedAccounts.has(row.receiver_account_id))
    .sort((a, b) => rowTimeMs(b) - rowTimeMs(a) || a.id.localeCompare(b.id));

  return {
    rows: finalRows,
    hopsQueried,
    nodeCount: visitedAccounts.size,
    edgeCount: finalRows.length,
    truncated,
    truncationReasons
  };
}
