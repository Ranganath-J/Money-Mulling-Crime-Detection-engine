import PDFDocument from 'pdfkit';
import type { RiskAssessment, TransactionRecord } from '../schemas/transaction.js';

export type CaseStatus =
  | 'open'
  | 'in_review'
  | 'escalated'
  | 'closed_confirmed'
  | 'closed_false_positive';

export type CaseNoteRecord = {
  id: string;
  caseId: string;
  author: string;
  note: string;
  createdAt: string;
};

export type InvestigationCaseRecord = {
  id: string;
  title: string;
  status: CaseStatus;
  priority: 'Monitor' | 'Review' | 'Investigation Alert';
  riskScore: number | null;
  analysisId: string | null;
  accountIds: string[];
  transactionIds: string[];
  findings: string[];
  summary: string;
  analystVerdict: string;
  createdAt: string;
  updatedAt: string;
  notes?: CaseNoteRecord[];
};

export type AnalysisExportData = {
  schemaVersion?: string;
  analysisId: string;
  status: string;
  fileName: string;
  createdAt?: string;
  summary?: {
    totalRows: number;
    acceptedRows: number;
    rejectedRows: number;
    nodeCount: number;
    edgeCount: number;
    patternCounts: Record<string, number>;
    scoredTransactionCount: number;
    unscoredTransactionCount: number;
  };
  thresholds?: Record<string, number>;
  processingStats?: {
    rowsProcessed: number;
    aiModelErrors: number;
    warnings: string[];
  };
  graph?: {
    nodes: Array<{
      id: string;
      inDegree: number;
      outDegree: number;
      transactionCount: number;
      incomingAmount: number;
      outgoingAmount: number;
      patternCount: number;
      riskScore: number | null;
      componentScores: Record<string, number | null>;
    }>;
    edges: Array<{
      id: string;
      source: string;
      target: string;
      transactionId: string;
      amount: number;
      timestamp: string;
      sourceTimestamp: string;
      riskAssessment: RiskAssessment;
      patternIds: string[];
    }>;
  };
  patterns?: Array<{
    id: string;
    pattern: string;
    severity: string;
    description: string;
    accountIds: string[];
    edgeIds: string[];
  }>;
  accounts?: Array<{
    id: string;
    inDegree: number;
    outDegree: number;
    transactionCount: number;
    incomingAmount: number;
    outgoingAmount: number;
    patternCount: number;
    riskScore: number | null;
    componentScores: Record<string, number | null>;
  }>;
  validationErrors?: Array<{
    rowNumber: number;
    transactionId?: string;
    errors: string[];
  }>;
  interpretation?: string[];
};

const COLORS = {
  brandDark: '#142a32',
  accent: '#216963',
  textStrong: '#1c3037',
  text: '#263a40',
  textMuted: '#5d7178',
  border: '#d6e2e3',
  surfaceSubtle: '#f4f8f8',
  alert: '#b95752',
  review: '#96651c',
  monitor: '#2f6d70',
} as const;

const PATTERN_LABELS: Record<string, string> = {
  cycle: 'Circular routing',
  'fan-in': 'Fan-in aggregation',
  'fan-out': 'Fan-out distribution',
  'layered-chain': 'Layered shell chain',
  'rapid-pass-through': 'Rapid pass-through',
  'high-velocity': 'High-velocity transfers',
};

const CASE_STATUS_LABELS: Record<string, string> = {
  open: 'Open',
  in_review: 'In Review',
  escalated: 'Escalated',
  closed_confirmed: 'Closed — Confirmed Muling',
  closed_false_positive: 'Closed — False Positive',
};

function formatCurrency(value: number, currency = 'USD'): string {
  return new Intl.NumberFormat('en-US', {
    style: 'currency',
    currency,
    maximumFractionDigits: 2,
  }).format(value);
}

function formatScore(score: number | null | undefined): string {
  if (score == null || !Number.isFinite(score)) return 'N/A';
  return `${score.toFixed(1)} / 100`;
}

function formatTimestamp(value: string | Date | undefined | null): string {
  if (!value) return 'N/A';
  const date = value instanceof Date ? value : new Date(value);
  if (!Number.isFinite(date.getTime())) return String(value);
  return date.toISOString().replace('T', ' ').replace(/\.\d{3}Z$/, ' UTC');
}

function formatComponentScores(scores: Record<string, number | null> | undefined): string {
  if (!scores) return 'N/A';
  const tx = scores.transaction_classifier;
  const anom = scores.anomaly_detector;
  const gnn = scores.gnn_detector;
  const part = (label: string, val: number | null | undefined) =>
    `${label}:${val == null ? 'N/A' : val.toFixed(1)}`;
  return `${part('TX', tx)} | ${part('Anom', anom)} | ${part('GNN', gnn)}`;
}

function renderDocument(build: (doc: PDFKit.PDFDocument) => void): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    const doc = new PDFDocument({
      size: 'A4',
      margin: 42,
      bufferPages: true,
      info: {
        Title: 'Money Muling Investigation Report',
        Author: 'Money Muling Crime Detection Engine',
      },
    });
    const chunks: Buffer[] = [];
    doc.on('data', (chunk: Buffer) => chunks.push(chunk));
    doc.on('end', () => resolve(Buffer.concat(chunks)));
    doc.on('error', reject);

    build(doc);

    const range = doc.bufferedPageRange();
    for (let i = range.start; i < range.start + range.count; i++) {
      doc.switchToPage(i);
      const bottomY = doc.page.height - 28;
      doc
        .font('Helvetica')
        .fontSize(8)
        .fillColor(COLORS.textMuted)
        .text(
          `Money Muling Crime Detection Engine · Confidential Investigation Output · Page ${i + 1} of ${range.count}`,
          42,
          bottomY,
          { width: doc.page.width - 84, align: 'center', lineBreak: false }
        );
    }

    doc.end();
  });
}

function ensureSpace(doc: PDFKit.PDFDocument, requiredHeight: number): void {
  const usableBottom = doc.page.height - doc.page.margins.bottom - 20;
  if (doc.y + requiredHeight > usableBottom) {
    doc.addPage();
  }
}

function drawHeaderBanner(
  doc: PDFKit.PDFDocument,
  eyebrow: string,
  title: string,
  subtitle: string
): void {
  const left = doc.page.margins.left;
  const width = doc.page.width - doc.page.margins.left - doc.page.margins.right;
  const startY = doc.y;

  doc.rect(left, startY, width, 64).fill(COLORS.brandDark);
  doc
    .font('Helvetica-Bold')
    .fontSize(8)
    .fillColor('#aad5cf')
    .text(eyebrow.toUpperCase(), left + 14, startY + 11, { width: width - 28 });
  doc
    .font('Helvetica-Bold')
    .fontSize(15)
    .fillColor('#ffffff')
    .text(title, left + 14, startY + 23, { width: width - 28 });
  doc
    .font('Helvetica')
    .fontSize(8.5)
    .fillColor('#d7e6e5')
    .text(subtitle, left + 14, startY + 43, { width: width - 28 });

  doc.y = startY + 76;
}

function drawSectionHeading(doc: PDFKit.PDFDocument, title: string, subtitle?: string): void {
  ensureSpace(doc, 38);
  const left = doc.page.margins.left;
  const width = doc.page.width - doc.page.margins.left - doc.page.margins.right;

  doc.moveDown(0.35);
  doc
    .font('Helvetica-Bold')
    .fontSize(11.5)
    .fillColor(COLORS.textStrong)
    .text(title, left, doc.y, { width });
  if (subtitle) {
    doc
      .font('Helvetica')
      .fontSize(8.5)
      .fillColor(COLORS.textMuted)
      .text(subtitle, left, doc.y + 1, { width });
  }
  const lineY = doc.y + 4;
  doc
    .moveTo(left, lineY)
    .lineTo(left + width, lineY)
    .lineWidth(0.75)
    .strokeColor(COLORS.border)
    .stroke();
  doc.y = lineY + 8;
}

function drawKeyValueGrid(
  doc: PDFKit.PDFDocument,
  entries: Array<{ label: string; value: string }>,
  columns = 2
): void {
  const left = doc.page.margins.left;
  const width = doc.page.width - doc.page.margins.left - doc.page.margins.right;
  const colGap = 10;
  const colWidth = (width - colGap * (columns - 1)) / columns;
  const rowHeight = 34;

  for (let i = 0; i < entries.length; i += columns) {
    ensureSpace(doc, rowHeight + 4);
    const rowY = doc.y;
    for (let c = 0; c < columns && i + c < entries.length; c++) {
      const entry = entries[i + c]!;
      const x = left + c * (colWidth + colGap);
      doc.rect(x, rowY, colWidth, rowHeight).fillAndStroke(COLORS.surfaceSubtle, COLORS.border);
      doc
        .font('Helvetica')
        .fontSize(7.5)
        .fillColor(COLORS.textMuted)
        .text(entry.label, x + 8, rowY + 6, { width: colWidth - 16, lineBreak: false });
      doc
        .font('Helvetica-Bold')
        .fontSize(9.5)
        .fillColor(COLORS.textStrong)
        .text(entry.value, x + 8, rowY + 17, { width: colWidth - 16, ellipsis: true, lineBreak: false });
    }
    doc.y = rowY + rowHeight + 6;
  }
}

type TableColumn = {
  header: string;
  width: number;
  align?: 'left' | 'right';
};

function drawTable(
  doc: PDFKit.PDFDocument,
  columns: TableColumn[],
  rows: string[][]
): void {
  const left = doc.page.margins.left;
  const totalWidth = columns.reduce((sum, col) => sum + col.width, 0);

  const drawHeaderRow = () => {
    ensureSpace(doc, 24);
    const y = doc.y;
    doc.rect(left, y, totalWidth, 20).fill(COLORS.brandDark);
    let x = left;
    for (const col of columns) {
      doc
        .font('Helvetica-Bold')
        .fontSize(7.5)
        .fillColor('#ffffff')
        .text(col.header, x + 5, y + 6, {
          width: col.width - 10,
          align: col.align ?? 'left',
          lineBreak: false,
        });
      x += col.width;
    }
    doc.y = y + 20;
  };

  drawHeaderRow();

  rows.forEach((row, index) => {
    doc.font('Helvetica').fontSize(7.5);
    const cellHeights = row.map((text, colIndex) => {
      const col = columns[colIndex]!;
      return doc.heightOfString(text || '—', { width: col.width - 10 });
    });
    const rowHeight = Math.max(18, Math.max(...cellHeights) + 8);

    const usableBottom = doc.page.height - doc.page.margins.bottom - 20;
    if (doc.y + rowHeight > usableBottom) {
      doc.addPage();
      drawHeaderRow();
    }

    const y = doc.y;
    if (index % 2 === 1) {
      doc.rect(left, y, totalWidth, rowHeight).fill(COLORS.surfaceSubtle);
    }
    doc
      .moveTo(left, y + rowHeight)
      .lineTo(left + totalWidth, y + rowHeight)
      .lineWidth(0.5)
      .strokeColor(COLORS.border)
      .stroke();

    let x = left;
    row.forEach((text, colIndex) => {
      const col = columns[colIndex]!;
      doc
        .font('Helvetica')
        .fontSize(7.5)
        .fillColor(COLORS.text)
        .text(text || '—', x + 5, y + 4, {
          width: col.width - 10,
          align: col.align ?? 'left',
        });
      x += col.width;
    });
    doc.y = y + rowHeight;
  });

  doc.moveDown(0.5);
}

function drawCaseBlock(
  doc: PDFKit.PDFDocument,
  item: InvestigationCaseRecord
): void {
  ensureSpace(doc, 90);
  const left = doc.page.margins.left;
  const width = doc.page.width - doc.page.margins.left - doc.page.margins.right;
  const statusLabel = CASE_STATUS_LABELS[item.status] ?? item.status;

  doc
    .font('Helvetica-Bold')
    .fontSize(10)
    .fillColor(COLORS.accent)
    .text(`${item.id} · ${item.title}`, left, doc.y, { width });

  doc
    .font('Helvetica')
    .fontSize(8)
    .fillColor(COLORS.textMuted)
    .text(
      `Status: ${statusLabel}   |   Priority: ${item.priority}   |   Risk Score: ${formatScore(item.riskScore)}   |   Verdict: ${item.analystVerdict}   |   Updated: ${formatTimestamp(item.updatedAt)}`,
      left,
      doc.y + 2,
      { width }
    );

  if (item.summary) {
    doc
      .font('Helvetica')
      .fontSize(8.5)
      .fillColor(COLORS.text)
      .text(item.summary, left, doc.y + 4, { width });
  }

  if (item.accountIds.length) {
    doc
      .font('Helvetica-Bold')
      .fontSize(8)
      .fillColor(COLORS.textStrong)
      .text(`Involved Accounts (${item.accountIds.length}): `, left, doc.y + 4, {
        width,
        continued: true,
      })
      .font('Helvetica')
      .fillColor(COLORS.text)
      .text(item.accountIds.slice(0, 25).join(', ') + (item.accountIds.length > 25 ? ` (+${item.accountIds.length - 25} more)` : ''));
  }

  if (item.findings.length) {
    doc
      .font('Helvetica-Bold')
      .fontSize(8)
      .fillColor(COLORS.textStrong)
      .text('Key Findings:', left, doc.y + 4, { width });
    for (const finding of item.findings.slice(0, 8)) {
      ensureSpace(doc, 14);
      doc
        .font('Helvetica')
        .fontSize(8)
        .fillColor(COLORS.text)
        .text(`• ${finding}`, left + 8, doc.y + 1, { width: width - 8 });
    }
  }

  if (item.notes && item.notes.length > 0) {
    doc
      .font('Helvetica-Bold')
      .fontSize(8)
      .fillColor(COLORS.textStrong)
      .text(`Investigator Notes (${item.notes.length}):`, left, doc.y + 4, { width });
    for (const note of item.notes.slice(0, 10)) {
      ensureSpace(doc, 20);
      doc
        .font('Helvetica-Bold')
        .fontSize(7.5)
        .fillColor(COLORS.textMuted)
        .text(`[${formatTimestamp(note.createdAt)}] ${note.author}: `, left + 8, doc.y + 2, {
          width: width - 8,
          continued: true,
        })
        .font('Helvetica')
        .fillColor(COLORS.text)
        .text(note.note);
    }
  }

  doc.moveDown(0.6);
}

export async function generateAnalysisPdfReport(params: {
  analysisId: string;
  fileName: string;
  createdAt?: string | Date;
  result: AnalysisExportData;
  cases: InvestigationCaseRecord[];
}): Promise<Buffer> {
  const { analysisId, fileName, createdAt, result, cases } = params;
  const summary = result.summary;
  const edges = result.graph?.edges ?? [];
  const patterns = result.patterns ?? [];
  const accounts = result.accounts ?? [];
  const validationErrors = result.validationErrors ?? [];

  const alertCount = edges.filter((e) => (e.riskAssessment.finalScore ?? -1) >= 75).length;
  const reviewCount = edges.filter((e) => {
    const s = e.riskAssessment.finalScore;
    return s != null && s >= 40 && s < 75;
  }).length;
  const monitorCount = edges.filter((e) => {
    const s = e.riskAssessment.finalScore;
    return s != null && s < 40;
  }).length;
  const totalVolume = edges.reduce((sum, e) => sum + Number(e.amount || 0), 0);

  return renderDocument((doc) => {
    drawHeaderBanner(
      doc,
      'Financial Crime Investigation & Network Intelligence',
      `Investigation Report · ${fileName}`,
      `Analysis ID: ${analysisId}   |   Generated: ${formatTimestamp(new Date())}`
    );

    drawSectionHeading(doc, '1. Executive Summary & Dataset Telemetry');
    drawKeyValueGrid(
      doc,
      [
        { label: 'Source Dataset', value: fileName },
        { label: 'Analysis Created', value: formatTimestamp(createdAt ?? result.createdAt) },
        { label: 'Linked Investigated Cases', value: `${cases.length}` },
        { label: 'Total Directed Volume', value: formatCurrency(totalVolume) },
        { label: 'Graph Nodes / Edges', value: `${summary?.nodeCount ?? 0} accounts / ${summary?.edgeCount ?? 0} transfers` },
        { label: 'Rows Accepted / Rejected', value: `${summary?.acceptedRows ?? 0} accepted / ${summary?.rejectedRows ?? 0} rejected` },
        { label: 'Risk Band Breakdown', value: `Alert: ${alertCount} · Review: ${reviewCount} · Monitor: ${monitorCount}` },
        { label: 'Deterministic Findings', value: `${patterns.length} pattern findings` },
      ],
      2
    );

    drawSectionHeading(
      doc,
      '2. Linked Investigated Cases',
      cases.length
        ? `${cases.length} formal investigation case(s) associated with this dataset or its involved accounts.`
        : 'No formal investigation case has been opened for this dataset yet; priority findings below serve as candidates.'
    );

    if (cases.length > 0) {
      for (const item of cases) {
        drawCaseBlock(doc, item);
      }
    } else {
      const topRiskAccounts = [...accounts]
        .sort((a, b) => (b.riskScore ?? -1) - (a.riskScore ?? -1) || b.patternCount - a.patternCount)
        .slice(0, 5);
      doc
        .font('Helvetica')
        .fontSize(8.5)
        .fillColor(COLORS.textMuted)
        .text(
          'Tip: Use "Open Investigation Case" in Network Explorer or "Generate Cases from Flagged Alerts" in Investigation Cases to open formal case tracking with analyst verdicts and audit notes.',
          doc.page.margins.left,
          doc.y,
          { width: doc.page.width - doc.page.margins.left - doc.page.margins.right }
        );
      if (topRiskAccounts.length) {
        doc.moveDown(0.35);
        doc
          .font('Helvetica-Bold')
          .fontSize(8.5)
          .fillColor(COLORS.textStrong)
          .text(
            `Top Priority Candidate Accounts: ${topRiskAccounts.map((a) => `${a.id} (${formatScore(a.riskScore)}, ${a.patternCount} findings)`).join(' · ')}`
          );
      }
      doc.moveDown(0.5);
    }

    drawSectionHeading(
      doc,
      '3. Detected Graph Topology Patterns',
      `Deterministic structural signals across ${summary?.edgeCount ?? edges.length} directed transfers`
    );

    const patternCounts = summary?.patternCounts ?? {};
    drawKeyValueGrid(
      doc,
      [
        { label: 'Circular Routing (Cycles)', value: `${patternCounts.cycle ?? 0}` },
        { label: 'Fan-in Aggregation', value: `${patternCounts['fan-in'] ?? 0}` },
        { label: 'Fan-out Distribution', value: `${patternCounts['fan-out'] ?? 0}` },
        { label: 'Layered Shell Chains', value: `${patternCounts['layered-chain'] ?? 0}` },
        { label: 'Rapid Pass-through', value: `${patternCounts['rapid-pass-through'] ?? 0}` },
        { label: 'High-velocity Transfers', value: `${patternCounts['high-velocity'] ?? 0}` },
      ],
      3
    );

    if (patterns.length > 0) {
      drawTable(
        doc,
        [
          { header: 'Pattern', width: 95 },
          { header: 'Severity', width: 48 },
          { header: 'Description', width: 205 },
          { header: 'Accounts', width: 90 },
          { header: 'Transfers', width: 73 },
        ],
        patterns.slice(0, 40).map((p) => [
          PATTERN_LABELS[p.pattern] ?? p.pattern,
          p.severity.toUpperCase(),
          p.description,
          p.accountIds.slice(0, 6).join(', ') + (p.accountIds.length > 6 ? ` (+${p.accountIds.length - 6})` : ''),
          p.edgeIds.slice(0, 4).join(', ') + (p.edgeIds.length > 4 ? ` (+${p.edgeIds.length - 4})` : ''),
        ])
      );
      if (patterns.length > 40) {
        doc
          .font('Helvetica')
          .fontSize(8)
          .fillColor(COLORS.textMuted)
          .text(`Showing top 40 of ${patterns.length} pattern findings. Full raw payload is preserved in the JSON export.`);
        doc.moveDown(0.4);
      }
    }

    drawSectionHeading(
      doc,
      '4. Accounts Flagged for Investigator Review',
      `Showing up to 40 highest-risk accounts out of ${accounts.length} flagged accounts`
    );

    if (accounts.length > 0) {
      const sortedAccounts = [...accounts].sort(
        (a, b) => (b.riskScore ?? -1) - (a.riskScore ?? -1) || b.patternCount - a.patternCount
      );
      drawTable(
        doc,
        [
          { header: 'Account ID', width: 95 },
          { header: 'In / Out', width: 48 },
          { header: 'Incoming', width: 76, align: 'right' },
          { header: 'Outgoing', width: 76, align: 'right' },
          { header: 'Avg AI Risk', width: 65, align: 'right' },
          { header: 'Component Scores', width: 111 },
          { header: 'Findings', width: 40, align: 'right' },
        ],
        sortedAccounts.slice(0, 40).map((acc) => [
          acc.id,
          `${acc.inDegree} / ${acc.outDegree}`,
          formatCurrency(acc.incomingAmount),
          formatCurrency(acc.outgoingAmount),
          formatScore(acc.riskScore),
          formatComponentScores(acc.componentScores),
          String(acc.patternCount),
        ])
      );
    } else {
      doc
        .font('Helvetica')
        .fontSize(8.5)
        .fillColor(COLORS.textMuted)
        .text('No accounts met the review threshold (>= 40 AI risk or pattern involvement).');
      doc.moveDown(0.5);
    }

    const flaggedEdges = [...edges]
      .filter((e) => (e.riskAssessment.finalScore ?? 0) >= 40 || e.patternIds.length > 0)
      .sort((a, b) => (b.riskAssessment.finalScore ?? -1) - (a.riskAssessment.finalScore ?? -1));

    drawSectionHeading(
      doc,
      '5. High-Risk & Flagged Transaction Evidence',
      `Showing up to 40 highest-risk transfers (${flaggedEdges.length} flagged out of ${edges.length} total)`
    );

    if (flaggedEdges.length > 0) {
      drawTable(
        doc,
        [
          { header: 'TX ID', width: 68 },
          { header: 'Route (Sender -> Receiver)', width: 120 },
          { header: 'Amount', width: 66, align: 'right' },
          { header: 'Score / Band', width: 78 },
          { header: 'Models', width: 92 },
          { header: 'Primary Reasons', width: 87 },
        ],
        flaggedEdges.slice(0, 40).map((edge) => [
          edge.transactionId,
          `${edge.source} -> ${edge.target}`,
          formatCurrency(edge.amount),
          `${formatScore(edge.riskAssessment.finalScore)}\n${edge.riskAssessment.category ?? 'Unavailable'}`,
          formatComponentScores(edge.riskAssessment.componentScores),
          (edge.riskAssessment.reasons ?? []).slice(0, 2).join('; ') || '—',
        ])
      );
    } else {
      doc
        .font('Helvetica')
        .fontSize(8.5)
        .fillColor(COLORS.textMuted)
        .text('No transfers in this dataset exceeded the Review (>= 40) risk threshold or pattern trigger.');
      doc.moveDown(0.5);
    }

    if (validationErrors.length > 0) {
      drawSectionHeading(
        doc,
        '6. Rejected & Validation Error Rows',
        `${validationErrors.length} row(s) were excluded or flagged during ingestion`
      );
      drawTable(
        doc,
        [
          { header: 'Row #', width: 45, align: 'right' },
          { header: 'Transaction ID', width: 110 },
          { header: 'Validation / Duplicate Error', width: 356 },
        ],
        validationErrors.slice(0, 50).map((err) => [
          String(err.rowNumber),
          err.transactionId ?? '—',
          err.errors.join(' '),
        ])
      );
    }

    drawSectionHeading(doc, validationErrors.length > 0 ? '7. Methodology & Compliance Notes' : '6. Methodology & Compliance Notes');
    const notes = result.interpretation?.length
      ? result.interpretation
      : [
          'Pattern findings are deterministic indicators for review, not proof of wrongdoing.',
          'AI component scores use Transaction Classifier (40%), Behavioural Anomaly Detector (20%), and PyG GNN (40%) weights when all components are available.',
        ];
    for (const line of notes) {
      ensureSpace(doc, 18);
      doc
        .font('Helvetica')
        .fontSize(8)
        .fillColor(COLORS.textMuted)
        .text(`• ${line}`, doc.page.margins.left, doc.y + 1, {
          width: doc.page.width - doc.page.margins.left - doc.page.margins.right,
        });
    }
  });
}

export async function generateCasePdfReport(params: {
  investigationCase: InvestigationCaseRecord;
  transactions: TransactionRecord[];
  analysis: { id: string; fileName: string; summary?: Record<string, unknown> | null } | null;
  notes: CaseNoteRecord[];
}): Promise<Buffer> {
  const { investigationCase, transactions, analysis, notes } = params;
  const totalVolume = transactions.reduce((sum, tx) => sum + Number(tx.amount || 0), 0);

  return renderDocument((doc) => {
    drawHeaderBanner(
      doc,
      'Money Muling Crime Detection · Case Dossier',
      `${investigationCase.id} · ${investigationCase.title}`,
      `Generated: ${formatTimestamp(new Date())}   |   Status: ${CASE_STATUS_LABELS[investigationCase.status] ?? investigationCase.status}`
    );

    drawSectionHeading(doc, '1. Case Overview & Verdict');
    drawKeyValueGrid(
      doc,
      [
        { label: 'Case Identifier', value: investigationCase.id },
        { label: 'Priority Band', value: investigationCase.priority },
        { label: 'Workflow Status', value: CASE_STATUS_LABELS[investigationCase.status] ?? investigationCase.status },
        { label: 'Analyst Verdict', value: investigationCase.analystVerdict },
        { label: 'Case Risk Score', value: formatScore(investigationCase.riskScore) },
        { label: 'Linked Transactions / Volume', value: `${transactions.length} tx (${formatCurrency(totalVolume)})` },
        { label: 'Involved Accounts', value: `${investigationCase.accountIds.length} account(s)` },
        { label: 'Linked CSV Analysis', value: analysis ? `${analysis.fileName} (${analysis.id.slice(0, 8)}…)` : 'Standalone / Live Ledger' },
      ],
      2
    );

    if (investigationCase.summary) {
      drawSectionHeading(doc, '2. Executive Summary');
      doc
        .font('Helvetica')
        .fontSize(9)
        .fillColor(COLORS.text)
        .text(investigationCase.summary, doc.page.margins.left, doc.y, {
          width: doc.page.width - doc.page.margins.left - doc.page.margins.right,
        });
      doc.moveDown(0.5);
    }

    drawSectionHeading(doc, '3. Involved Accounts & Risk Findings');
    doc
      .font('Helvetica-Bold')
      .fontSize(8.5)
      .fillColor(COLORS.textStrong)
      .text('Accounts Under Investigation:', doc.page.margins.left, doc.y);
    doc
      .font('Helvetica')
      .fontSize(8.5)
      .fillColor(COLORS.text)
      .text(
        investigationCase.accountIds.length ? investigationCase.accountIds.join(', ') : 'None specified',
        doc.page.margins.left,
        doc.y + 2,
        { width: doc.page.width - doc.page.margins.left - doc.page.margins.right }
      );
    doc.moveDown(0.4);

    if (investigationCase.findings.length > 0) {
      doc
        .font('Helvetica-Bold')
        .fontSize(8.5)
        .fillColor(COLORS.textStrong)
        .text('Detected Findings & Model Indicators:', doc.page.margins.left, doc.y);
      for (const finding of investigationCase.findings) {
        ensureSpace(doc, 16);
        doc
          .font('Helvetica')
          .fontSize(8)
          .fillColor(COLORS.text)
          .text(`• ${finding}`, doc.page.margins.left + 8, doc.y + 2, {
            width: doc.page.width - doc.page.margins.left - doc.page.margins.right - 8,
          });
      }
      doc.moveDown(0.5);
    }

    drawSectionHeading(
      doc,
      '4. Linked Transaction Evidence',
      `${transactions.length} persisted transaction record(s) linked to this investigation case`
    );

    if (transactions.length > 0) {
      drawTable(
        doc,
        [
          { header: 'TX ID', width: 72 },
          { header: 'Sender -> Receiver', width: 120 },
          { header: 'Amount', width: 65, align: 'right' },
          { header: 'Timestamp', width: 82 },
          { header: 'Risk / Band', width: 78 },
          { header: 'Component Scores', width: 94 },
        ],
        transactions.slice(0, 60).map((tx) => [
          tx.id,
          `${tx.senderAccountId} -> ${tx.receiverAccountId}`,
          formatCurrency(tx.amount, tx.currency),
          formatTimestamp(tx.timestamp),
          `${formatScore(tx.riskAssessment?.finalScore)}\n${tx.riskAssessment?.category ?? 'Unavailable'}`,
          formatComponentScores(tx.riskAssessment?.componentScores),
        ])
      );
    } else {
      doc
        .font('Helvetica')
        .fontSize(8.5)
        .fillColor(COLORS.textMuted)
        .text('No persisted ledger transactions are attached to this case yet.');
      doc.moveDown(0.5);
    }

    drawSectionHeading(doc, '5. Investigator Audit Trail & Notes', `${notes.length} note(s) recorded`);
    if (notes.length > 0) {
      for (const note of notes) {
        ensureSpace(doc, 26);
        doc
          .font('Helvetica-Bold')
          .fontSize(8)
          .fillColor(COLORS.accent)
          .text(`${note.author} · ${formatTimestamp(note.createdAt)}`);
        doc
          .font('Helvetica')
          .fontSize(8.5)
          .fillColor(COLORS.text)
          .text(note.note, doc.page.margins.left, doc.y + 2, {
            width: doc.page.width - doc.page.margins.left - doc.page.margins.right,
          });
        doc.moveDown(0.4);
      }
    } else {
      doc
        .font('Helvetica')
        .fontSize(8.5)
        .fillColor(COLORS.textMuted)
        .text('No investigator notes have been added to this case yet.');
    }
  });
}

