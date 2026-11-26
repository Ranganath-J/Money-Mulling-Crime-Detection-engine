import { randomUUID } from 'node:crypto';
import { Router } from 'express';
import { z } from 'zod';
import { pool } from '../config/database.js';
import { rowToTransaction } from '../schemas/transaction.js';
import {
  generateCasePdfReport,
  type AnalysisExportData,
  type CaseNoteRecord,
  type CaseStatus,
  type InvestigationCaseRecord,
} from '../services/pdf-report.js';

export const casesRouter = Router();

const caseStatusSchema = z.enum([
  'open',
  'in_review',
  'escalated',
  'closed_confirmed',
  'closed_false_positive',
]);

const casePrioritySchema = z.enum(['Monitor', 'Review', 'Investigation Alert']);

const createCaseSchema = z.object({
  title: z.string().trim().min(1).max(200),
  priority: casePrioritySchema.optional(),
  status: caseStatusSchema.optional(),
  riskScore: z.number().min(0).max(100).nullable().optional(),
  analysisId: z.string().uuid().nullable().optional(),
  accountIds: z.array(z.string().trim().min(1).max(120)).max(500).optional(),
  transactionIds: z.array(z.string().trim().min(1).max(120)).max(500).optional(),
  findings: z.array(z.string().trim().min(1).max(500)).max(200).optional(),
  summary: z.string().trim().max(4000).optional(),
  analystVerdict: z.string().trim().min(1).max(100).optional(),
  initialNote: z.string().trim().max(2000).optional(),
});

const updateCaseSchema = z.object({
  title: z.string().trim().min(1).max(200).optional(),
  status: caseStatusSchema.optional(),
  priority: casePrioritySchema.optional(),
  summary: z.string().trim().max(4000).optional(),
  analystVerdict: z.string().trim().min(1).max(100).optional(),
});

const addNoteSchema = z.object({
  author: z.string().trim().min(1).max(100).default('Investigator'),
  note: z.string().trim().min(1).max(2000),
});

function parseJsonArray(value: unknown): string[] {
  if (Array.isArray(value)) return value.map((item) => String(item));
  if (typeof value === 'string') {
    try {
      const parsed = JSON.parse(value);
      return Array.isArray(parsed) ? parsed.map((item) => String(item)) : [];
    } catch {
      return [];
    }
  }
  return [];
}

function rowToCase(row: Record<string, unknown>): InvestigationCaseRecord & {
  noteCount?: number;
  analysisFileName?: string | null;
} {
  return {
    id: String(row.id),
    title: String(row.title),
    status: String(row.status) as CaseStatus,
    priority: String(row.priority) as 'Monitor' | 'Review' | 'Investigation Alert',
    riskScore: row.risk_score == null ? null : Number(row.risk_score),
    analysisId: row.analysis_id ? String(row.analysis_id) : null,
    accountIds: parseJsonArray(row.account_ids),
    transactionIds: parseJsonArray(row.transaction_ids),
    findings: parseJsonArray(row.findings),
    summary: String(row.summary ?? ''),
    analystVerdict: String(row.analyst_verdict ?? 'pending'),
    createdAt: new Date(String(row.created_at)).toISOString(),
    updatedAt: new Date(String(row.updated_at)).toISOString(),
    ...(row.note_count !== undefined ? { noteCount: Number(row.note_count) } : {}),
    ...(row.analysis_file_name !== undefined
      ? { analysisFileName: row.analysis_file_name ? String(row.analysis_file_name) : null }
      : {}),
  };
}

function rowToNote(row: Record<string, unknown>): CaseNoteRecord {
  return {
    id: String(row.id),
    caseId: String(row.case_id),
    author: String(row.author),
    note: String(row.note),
    createdAt: new Date(String(row.created_at)).toISOString(),
  };
}

function priorityFromScore(score: number | null): 'Monitor' | 'Review' | 'Investigation Alert' {
  if (score == null) return 'Review';
  if (score >= 75) return 'Investigation Alert';
  if (score >= 40) return 'Review';
  return 'Monitor';
}

function makeCaseId(): string {
  return `CASE-${randomUUID().slice(0, 8).toUpperCase()}`;
}

export async function getLinkedCasesForAnalysis(
  analysisId: string,
  accountIds: string[],
  transactionIds: string[]
): Promise<InvestigationCaseRecord[]> {
  if (!pool) return [];
  const result = await pool.query<Record<string, unknown>>(
    `SELECT *
     FROM investigation_cases
     WHERE analysis_id = $1
        OR ($2::text[] <> '{}'::text[] AND account_ids ?| $2::text[])
        OR ($3::text[] <> '{}'::text[] AND transaction_ids ?| $3::text[])
     ORDER BY updated_at DESC`,
    [analysisId, accountIds, transactionIds]
  );

  if (!result.rows.length) return [];

  const caseIds = result.rows.map((row) => String(row.id));
  const notesResult = await pool.query<Record<string, unknown>>(
    `SELECT *
     FROM investigation_case_notes
     WHERE case_id = ANY($1::text[])
     ORDER BY created_at DESC`,
    [caseIds]
  );
  const notesByCase = new Map<string, CaseNoteRecord[]>();
  for (const noteRow of notesResult.rows) {
    const note = rowToNote(noteRow);
    const list = notesByCase.get(note.caseId) ?? [];
    list.push(note);
    notesByCase.set(note.caseId, list);
  }

  return result.rows.map((row) => {
    const item = rowToCase(row);
    return {
      ...item,
      notes: notesByCase.get(item.id) ?? [],
    };
  });
}

casesRouter.get('/cases', async (request, response, next) => {
  if (!pool) {
    response.status(503).json({ error: { code: 'DATABASE_UNAVAILABLE', message: 'DATABASE_URL is not configured' } });
    return;
  }

  const statusFilter = typeof request.query.status === 'string' ? request.query.status : 'all';
  const priorityFilter = typeof request.query.priority === 'string' ? request.query.priority : 'all';
  const search = typeof request.query.search === 'string' ? request.query.search.trim().toLowerCase() : '';

  try {
    const [listResult, countsResult] = await Promise.all([
      pool.query<Record<string, unknown>>(
        `SELECT c.*,
                a.file_name AS analysis_file_name,
                COALESCE(n.note_count, 0)::int AS note_count
         FROM investigation_cases AS c
         LEFT JOIN transaction_analyses AS a ON a.id = c.analysis_id
         LEFT JOIN (
           SELECT case_id, COUNT(*) AS note_count
           FROM investigation_case_notes
           GROUP BY case_id
         ) AS n ON n.case_id = c.id
         ORDER BY c.updated_at DESC, c.created_at DESC`
      ),
      pool.query<{
        total: number;
        open: number;
        in_review: number;
        escalated: number;
        closed_confirmed: number;
        closed_false_positive: number;
      }>(
        `SELECT
           COUNT(*)::int AS total,
           COUNT(*) FILTER (WHERE status = 'open')::int AS open,
           COUNT(*) FILTER (WHERE status = 'in_review')::int AS in_review,
           COUNT(*) FILTER (WHERE status = 'escalated')::int AS escalated,
           COUNT(*) FILTER (WHERE status = 'closed_confirmed')::int AS closed_confirmed,
           COUNT(*) FILTER (WHERE status = 'closed_false_positive')::int AS closed_false_positive
         FROM investigation_cases`
      ),
    ]);

    let cases = listResult.rows.map(rowToCase);
    if (statusFilter !== 'all') {
      cases = cases.filter((item) => item.status === statusFilter);
    }
    if (priorityFilter !== 'all') {
      cases = cases.filter((item) => item.priority === priorityFilter);
    }
    if (search) {
      cases = cases.filter((item) =>
        item.id.toLowerCase().includes(search)
        || item.title.toLowerCase().includes(search)
        || item.summary.toLowerCase().includes(search)
        || item.accountIds.some((acc) => acc.toLowerCase().includes(search))
        || item.transactionIds.some((tx) => tx.toLowerCase().includes(search))
      );
    }

    const row = countsResult.rows[0] ?? {
      total: 0,
      open: 0,
      in_review: 0,
      escalated: 0,
      closed_confirmed: 0,
      closed_false_positive: 0,
    };

    response.json({
      cases,
      counts: {
        total: row.total,
        open: row.open,
        inReview: row.in_review,
        escalated: row.escalated,
        closedConfirmed: row.closed_confirmed,
        closedFalsePositive: row.closed_false_positive,
      },
    });
  } catch (error) {
    next(error);
  }
});

casesRouter.post('/cases', async (request, response, next) => {
  if (!pool) {
    response.status(503).json({ error: { code: 'DATABASE_UNAVAILABLE', message: 'DATABASE_URL is not configured' } });
    return;
  }

  const parsed = createCaseSchema.safeParse(request.body);
  if (!parsed.success) {
    response.status(400).json({
      error: {
        code: 'INVALID_CASE',
        message: parsed.error.issues.map((i) => `${i.path.join('.') || 'body'}: ${i.message}`).join('; '),
      },
    });
    return;
  }

  const input = parsed.data;
  try {
    let accountIds = [...new Set(input.accountIds ?? [])];
    let transactionIds = [...new Set(input.transactionIds ?? [])];
    let findings = [...new Set(input.findings ?? [])];
    let riskScore = input.riskScore ?? null;
    let summary = input.summary ?? '';

    if (input.analysisId) {
      const analysisResult = await pool.query<{ file_name: string; status: string; result: unknown }>(
        'SELECT file_name, status, result FROM transaction_analyses WHERE id = $1',
        [input.analysisId]
      );
      const analysisRow = analysisResult.rows[0];
      if (!analysisRow) {
        response.status(404).json({ error: { code: 'ANALYSIS_NOT_FOUND', message: 'Linked analysis was not found.' } });
        return;
      }
      if (analysisRow.status === 'succeeded' && analysisRow.result && typeof analysisRow.result === 'object') {
        const exportData = analysisRow.result as AnalysisExportData;
        const edges = exportData.graph?.edges ?? [];
        const flaggedEdges = edges.filter((e) => (e.riskAssessment.finalScore ?? 0) >= 40 || e.patternIds.length > 0);
        const accounts = exportData.accounts ?? [];
        const patterns = exportData.patterns ?? [];

        if (!accountIds.length) {
          accountIds = [...new Set(accounts.slice(0, 50).map((a) => a.id))];
        }
        if (!transactionIds.length) {
          transactionIds = [...new Set(flaggedEdges.slice(0, 100).map((e) => e.transactionId))];
        }
        if (!findings.length) {
          findings = [...new Set(patterns.slice(0, 20).map((p) => `[${p.pattern}] ${p.description}`))];
        }
        if (riskScore === null) {
          const scores = flaggedEdges
            .map((e) => e.riskAssessment.finalScore)
            .filter((s): s is number => typeof s === 'number');
          if (scores.length) {
            riskScore = Math.round(Math.max(...scores) * 10) / 10;
          }
        }
        if (!summary) {
          summary = `Investigation opened from CSV network analysis "${analysisRow.file_name}" covering ${accounts.length} flagged account(s), ${patterns.length} detected graph pattern(s), and ${flaggedEdges.length} flagged transfer(s).`;
        }
      }
    } else if (transactionIds.length && (!accountIds.length || riskScore === null)) {
      const txResult = await pool.query<Record<string, unknown>>(
        'SELECT * FROM transactions WHERE id = ANY($1::text[])',
        [transactionIds]
      );
      const txs = txResult.rows.map(rowToTransaction);
      if (!accountIds.length) {
        accountIds = [...new Set(txs.flatMap((tx) => [tx.senderAccountId, tx.receiverAccountId]))];
      }
      if (!findings.length) {
        findings = [...new Set(txs.flatMap((tx) => [
          ...(tx.riskAssessment?.graphFindings ?? []).map((f) => `[graph] ${f}`),
          ...(tx.riskAssessment?.reasons ?? []),
        ]))].slice(0, 20);
      }
      if (riskScore === null) {
        const scores = txs
          .map((tx) => tx.riskAssessment?.finalScore)
          .filter((s): s is number => typeof s === 'number');
        if (scores.length) {
          riskScore = Math.round(Math.max(...scores) * 10) / 10;
        }
      }
    }

    const caseId = makeCaseId();
    const priority = input.priority ?? priorityFromScore(riskScore);
    const status = input.status ?? 'open';
    const analystVerdict = input.analystVerdict ?? 'pending';

    const insertResult = await pool.query<Record<string, unknown>>(
      `INSERT INTO investigation_cases (
         id, title, status, priority, risk_score, analysis_id,
         account_ids, transaction_ids, findings, summary, analyst_verdict
       ) VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, $8::jsonb, $9::jsonb, $10, $11)
       RETURNING *`,
      [
        caseId,
        input.title,
        status,
        priority,
        riskScore,
        input.analysisId ?? null,
        JSON.stringify(accountIds),
        JSON.stringify(transactionIds),
        JSON.stringify(findings),
        summary,
        analystVerdict,
      ]
    );

    if (input.initialNote) {
      await pool.query(
        'INSERT INTO investigation_case_notes (id, case_id, author, note) VALUES ($1, $2, $3, $4)',
        [randomUUID(), caseId, 'Investigator', input.initialNote]
      );
    }

    response.status(201).json({ case: rowToCase(insertResult.rows[0]!) });
  } catch (error) {
    next(error);
  }
});

casesRouter.post('/cases/auto-generate', async (_request, response, next) => {
  if (!pool) {
    response.status(503).json({ error: { code: 'DATABASE_UNAVAILABLE', message: 'DATABASE_URL is not configured' } });
    return;
  }

  try {
    const [existingCasesResult, analysesResult, alertTxResult] = await Promise.all([
      pool.query<{ analysis_id: string | null; transaction_ids: unknown; file_name: string | null }>(
        `SELECT c.analysis_id, c.transaction_ids, a.file_name
         FROM investigation_cases AS c
         LEFT JOIN transaction_analyses AS a ON a.id = c.analysis_id`
      ),
      pool.query<{ id: string; file_name: string; result: unknown }>(
        `SELECT id, file_name, result
         FROM transaction_analyses
         WHERE status = 'succeeded' AND result IS NOT NULL
         ORDER BY created_at DESC
         LIMIT 20`
      ),
      pool.query<Record<string, unknown>>(
        `SELECT *
         FROM transactions
         WHERE risk_assessment->>'category' = 'Investigation Alert'
         ORDER BY (risk_assessment->>'finalScore')::numeric DESC, occurred_at DESC
         LIMIT 200`
      ),
    ]);

    const existingAnalysisIds = new Set(
      existingCasesResult.rows.map((r) => r.analysis_id).filter((id): id is string => Boolean(id))
    );
    const existingFileNames = new Set(
      existingCasesResult.rows.map((r) => r.file_name).filter((name): name is string => Boolean(name))
    );
    const coveredTxIds = new Set(
      existingCasesResult.rows.flatMap((r) => parseJsonArray(r.transaction_ids))
    );

    const created: InvestigationCaseRecord[] = [];

    for (const analysisRow of analysesResult.rows) {
      if (existingAnalysisIds.has(analysisRow.id) || existingFileNames.has(analysisRow.file_name)) continue;
      existingFileNames.add(analysisRow.file_name);
      const exportData = analysisRow.result as AnalysisExportData;
      const edges = exportData.graph?.edges ?? [];
      const patterns = exportData.patterns ?? [];
      const accounts = exportData.accounts ?? [];
      const flaggedEdges = edges.filter((e) => (e.riskAssessment.finalScore ?? 0) >= 40 || e.patternIds.length > 0);

      if (!patterns.length && !flaggedEdges.length) continue;

      const scores = flaggedEdges
        .map((e) => e.riskAssessment.finalScore)
        .filter((s): s is number => typeof s === 'number');
      const maxScore = scores.length ? Math.round(Math.max(...scores) * 10) / 10 : null;
      const caseId = makeCaseId();
      const accountIds = [...new Set(accounts.slice(0, 50).map((a) => a.id))];
      const txIds = [...new Set(flaggedEdges.slice(0, 100).map((e) => e.transactionId))];
      const findings = [...new Set(patterns.slice(0, 15).map((p) => `[${p.pattern}] ${p.description}`))];
      const summary = `Network investigation generated from "${analysisRow.file_name}": ${patterns.length} pattern finding(s) across ${accounts.length} flagged account(s) and ${flaggedEdges.length} elevated-risk transfer(s).`;

      const inserted = await pool.query<Record<string, unknown>>(
        `INSERT INTO investigation_cases (
           id, title, status, priority, risk_score, analysis_id,
           account_ids, transaction_ids, findings, summary, analyst_verdict
         ) VALUES ($1, $2, 'open', $3, $4, $5, $6::jsonb, $7::jsonb, $8::jsonb, $9, 'pending')
         RETURNING *`,
        [
          caseId,
          `Network Review · ${analysisRow.file_name}`,
          priorityFromScore(maxScore),
          maxScore,
          analysisRow.id,
          JSON.stringify(accountIds),
          JSON.stringify(txIds),
          JSON.stringify(findings),
          summary,
        ]
      );
      created.push(rowToCase(inserted.rows[0]!));
      for (const txId of txIds) coveredTxIds.add(txId);
    }

    const uncoveredAlerts = alertTxResult.rows
      .map(rowToTransaction)
      .filter((tx) => !coveredTxIds.has(tx.id));

    const bySender = new Map<string, typeof uncoveredAlerts>();
    for (const tx of uncoveredAlerts) {
      const list = bySender.get(tx.senderAccountId) ?? [];
      list.push(tx);
      bySender.set(tx.senderAccountId, list);
    }

    for (const [senderId, txs] of [...bySender.entries()].slice(0, 10)) {
      const scores = txs
        .map((t) => t.riskAssessment?.finalScore)
        .filter((s): s is number => typeof s === 'number');
      const maxScore = scores.length ? Math.round(Math.max(...scores) * 10) / 10 : 75;
      const accountIds = [...new Set(txs.flatMap((t) => [t.senderAccountId, t.receiverAccountId]))];
      const txIds = txs.map((t) => t.id);
      const findings = [...new Set(txs.flatMap((t) => t.riskAssessment?.reasons ?? []))].slice(0, 12);
      const totalAmount = txs.reduce((sum, t) => sum + t.amount, 0);
      const caseId = makeCaseId();
      const summary = `Auto-escalated cluster for sender account ${senderId}: ${txs.length} Investigation Alert transfer(s) totaling $${totalAmount.toLocaleString('en-US', { maximumFractionDigits: 2 })}.`;

      const inserted = await pool.query<Record<string, unknown>>(
        `INSERT INTO investigation_cases (
           id, title, status, priority, risk_score, analysis_id,
           account_ids, transaction_ids, findings, summary, analyst_verdict
         ) VALUES ($1, $2, 'open', 'Investigation Alert', $3, NULL, $4::jsonb, $5::jsonb, $6::jsonb, $7, 'pending')
         RETURNING *`,
        [
          caseId,
          `High-Risk Sender Cluster · ${senderId}`,
          maxScore,
          JSON.stringify(accountIds),
          JSON.stringify(txIds),
          JSON.stringify(findings),
          summary,
        ]
      );
      created.push(rowToCase(inserted.rows[0]!));
    }

    response.status(created.length ? 201 : 200).json({
      createdCount: created.length,
      cases: created,
    });
  } catch (error) {
    next(error);
  }
});

casesRouter.get('/cases/:caseId', async (request, response, next) => {
  if (!pool) {
    response.status(503).json({ error: { code: 'DATABASE_UNAVAILABLE', message: 'DATABASE_URL is not configured' } });
    return;
  }

  try {
    const caseResult = await pool.query<Record<string, unknown>>(
      'SELECT * FROM investigation_cases WHERE id = $1',
      [request.params.caseId]
    );
    const row = caseResult.rows[0];
    if (!row) {
      response.status(404).json({ error: { code: 'CASE_NOT_FOUND', message: 'Investigation case was not found.' } });
      return;
    }

    const investigationCase = rowToCase(row);
    const [txResult, notesResult, analysisResult] = await Promise.all([
      investigationCase.transactionIds.length
        ? pool.query<Record<string, unknown>>(
            'SELECT * FROM transactions WHERE id = ANY($1::text[]) ORDER BY occurred_at DESC',
            [investigationCase.transactionIds]
          )
        : investigationCase.accountIds.length
          ? pool.query<Record<string, unknown>>(
              `SELECT * FROM transactions
               WHERE sender_account_id = ANY($1::text[]) OR receiver_account_id = ANY($1::text[])
               ORDER BY occurred_at DESC
               LIMIT 100`,
              [investigationCase.accountIds]
            )
          : Promise.resolve({ rows: [] as Record<string, unknown>[] }),
      pool.query<Record<string, unknown>>(
        'SELECT * FROM investigation_case_notes WHERE case_id = $1 ORDER BY created_at DESC',
        [investigationCase.id]
      ),
      investigationCase.analysisId
        ? pool.query<{ id: string; file_name: string; status: string; summary: unknown }>(
            'SELECT id, file_name, status, result->\'summary\' AS summary FROM transaction_analyses WHERE id = $1',
            [investigationCase.analysisId]
          )
        : Promise.resolve({ rows: [] }),
    ]);

    const analysisRow = analysisResult.rows[0];
    response.json({
      case: investigationCase,
      transactions: txResult.rows.map(rowToTransaction),
      notes: notesResult.rows.map(rowToNote),
      analysis: analysisRow
        ? {
            id: analysisRow.id,
            fileName: analysisRow.file_name,
            status: analysisRow.status,
            summary: analysisRow.summary as Record<string, unknown> | null,
          }
        : null,
    });
  } catch (error) {
    next(error);
  }
});

casesRouter.patch('/cases/:caseId', async (request, response, next) => {
  if (!pool) {
    response.status(503).json({ error: { code: 'DATABASE_UNAVAILABLE', message: 'DATABASE_URL is not configured' } });
    return;
  }

  const parsed = updateCaseSchema.safeParse(request.body);
  if (!parsed.success) {
    response.status(400).json({
      error: {
        code: 'INVALID_CASE_UPDATE',
        message: parsed.error.issues.map((i) => `${i.path.join('.') || 'body'}: ${i.message}`).join('; '),
      },
    });
    return;
  }

  const updates = parsed.data;
  try {
    const existing = await pool.query<Record<string, unknown>>(
      'SELECT * FROM investigation_cases WHERE id = $1',
      [request.params.caseId]
    );
    const current = existing.rows[0];
    if (!current) {
      response.status(404).json({ error: { code: 'CASE_NOT_FOUND', message: 'Investigation case was not found.' } });
      return;
    }

    const updated = await pool.query<Record<string, unknown>>(
      `UPDATE investigation_cases
       SET title = $2,
           status = $3,
           priority = $4,
           summary = $5,
           analyst_verdict = $6,
           updated_at = NOW()
       WHERE id = $1
       RETURNING *`,
      [
        request.params.caseId,
        updates.title ?? current.title,
        updates.status ?? current.status,
        updates.priority ?? current.priority,
        updates.summary ?? current.summary,
        updates.analystVerdict ?? current.analyst_verdict,
      ]
    );

    response.json({ case: rowToCase(updated.rows[0]!) });
  } catch (error) {
    next(error);
  }
});

casesRouter.delete('/cases/:caseId', async (request, response, next) => {
  if (!pool) {
    response.status(503).json({ error: { code: 'DATABASE_UNAVAILABLE', message: 'DATABASE_URL is not configured' } });
    return;
  }

  try {
    const deleted = await pool.query<{ id: string }>(
      'DELETE FROM investigation_cases WHERE id = $1 RETURNING id',
      [request.params.caseId]
    );
    if (!deleted.rows.length) {
      response.status(404).json({ error: { code: 'CASE_NOT_FOUND', message: 'Investigation case was not found.' } });
      return;
    }
    response.json({ deletedId: deleted.rows[0]!.id });
  } catch (error) {
    next(error);
  }
});

casesRouter.post('/cases/:caseId/notes', async (request, response, next) => {
  if (!pool) {
    response.status(503).json({ error: { code: 'DATABASE_UNAVAILABLE', message: 'DATABASE_URL is not configured' } });
    return;
  }

  const parsed = addNoteSchema.safeParse(request.body);
  if (!parsed.success) {
    response.status(400).json({
      error: {
        code: 'INVALID_NOTE',
        message: parsed.error.issues.map((i) => `${i.path.join('.') || 'body'}: ${i.message}`).join('; '),
      },
    });
    return;
  }

  try {
    const existing = await pool.query('SELECT id FROM investigation_cases WHERE id = $1', [request.params.caseId]);
    if (!existing.rows.length) {
      response.status(404).json({ error: { code: 'CASE_NOT_FOUND', message: 'Investigation case was not found.' } });
      return;
    }

    const noteId = randomUUID();
    const noteResult = await pool.query<Record<string, unknown>>(
      `INSERT INTO investigation_case_notes (id, case_id, author, note)
       VALUES ($1, $2, $3, $4)
       RETURNING *`,
      [noteId, request.params.caseId, parsed.data.author, parsed.data.note]
    );
    await pool.query('UPDATE investigation_cases SET updated_at = NOW() WHERE id = $1', [request.params.caseId]);

    response.status(201).json({ note: rowToNote(noteResult.rows[0]!) });
  } catch (error) {
    next(error);
  }
});

casesRouter.get('/cases/:caseId/export/pdf', async (request, response, next) => {
  if (!pool) {
    response.status(503).json({ error: { code: 'DATABASE_UNAVAILABLE', message: 'DATABASE_URL is not configured' } });
    return;
  }

  try {
    const caseResult = await pool.query<Record<string, unknown>>(
      'SELECT * FROM investigation_cases WHERE id = $1',
      [request.params.caseId]
    );
    const row = caseResult.rows[0];
    if (!row) {
      response.status(404).json({ error: { code: 'CASE_NOT_FOUND', message: 'Investigation case was not found.' } });
      return;
    }

    const investigationCase = rowToCase(row);
    const [txResult, notesResult, analysisResult] = await Promise.all([
      investigationCase.transactionIds.length
        ? pool.query<Record<string, unknown>>(
            'SELECT * FROM transactions WHERE id = ANY($1::text[]) ORDER BY occurred_at DESC',
            [investigationCase.transactionIds]
          )
        : investigationCase.accountIds.length
          ? pool.query<Record<string, unknown>>(
              `SELECT * FROM transactions
               WHERE sender_account_id = ANY($1::text[]) OR receiver_account_id = ANY($1::text[])
               ORDER BY occurred_at DESC
               LIMIT 100`,
              [investigationCase.accountIds]
            )
          : Promise.resolve({ rows: [] as Record<string, unknown>[] }),
      pool.query<Record<string, unknown>>(
        'SELECT * FROM investigation_case_notes WHERE case_id = $1 ORDER BY created_at DESC',
        [investigationCase.id]
      ),
      investigationCase.analysisId
        ? pool.query<{ id: string; file_name: string; summary: unknown }>(
            'SELECT id, file_name, result->\'summary\' AS summary FROM transaction_analyses WHERE id = $1',
            [investigationCase.analysisId]
          )
        : Promise.resolve({ rows: [] }),
    ]);

    const analysisRow = analysisResult.rows[0];
    const pdfBuffer = await generateCasePdfReport({
      investigationCase,
      transactions: txResult.rows.map(rowToTransaction),
      analysis: analysisRow
        ? {
            id: analysisRow.id,
            fileName: analysisRow.file_name,
            summary: analysisRow.summary as Record<string, unknown> | null,
          }
        : null,
      notes: notesResult.rows.map(rowToNote),
    });

    response
      .type('application/pdf')
      .set('Content-Disposition', `attachment; filename="${investigationCase.id}.pdf"`)
      .send(pdfBuffer);
  } catch (error) {
    next(error);
  }
});

