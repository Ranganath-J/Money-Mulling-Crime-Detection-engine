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
  cycle: 'Circular transfers',
  'fan-in': 'Many senders, one receiver',
  'fan-out': 'One sender, many receivers',
  'layered-chain': 'Multi-step transfer chain',
  'rapid-pass-through': 'Funds forwarded quickly',
  'high-velocity': 'Unusually frequent transfers',
};

const CASE_STATUS_LABELS: Record<string, string> = {
  open: 'Open',
  in_review: 'Under review',
  escalated: 'Escalated',
  closed_confirmed: 'Closed — Confirmed money muling',
  closed_false_positive: 'Closed — False Positive',
};

const VERDICT_LABELS: Record<string, string> = {
  pending: 'Pending review',
  confirmed_muling: 'Money muling confirmed',
  false_positive: 'False positive',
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
  const formatted = new Intl.DateTimeFormat('en-US', {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hourCycle: 'h23',
    timeZone: 'UTC',
  }).format(date);
  return `${formatted} UTC`;
}

function formatComponentScores(scores: Record<string, number | null> | undefined): string {
  if (!scores) return 'N/A';
  const tx = scores.transaction_classifier;
  const anom = scores.anomaly_detector;
  const gnn = scores.gnn_detector;
  const part = (label: string, val: number | null | undefined) =>
    `${label}: ${val == null ? 'Not available' : val.toFixed(1)}`;
  return `${part('Transaction', tx)}\n${part('Behavior', anom)}\n${part('Network', gnn)}`;
}

function formatVerdict(value: string): string {
  return VERDICT_LABELS[value] ?? value.replaceAll('_', ' ');
}

function formatPriority(value: string): string {
  if (value === 'Investigation Alert') return 'Priority investigation';
  if (value === 'Review') return 'Review recommended';
  if (value === 'Monitor') return 'Routine monitoring';
  return value;
}

function formatRiskCategory(value: string | null | undefined): string {
  if (value === 'Investigation Alert') return 'Priority investigation';
  if (value === 'Review') return 'Review recommended';
  if (value === 'Monitor') return 'Routine monitoring';
  return value ?? 'Not available';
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
      const bottomY = doc.page.height - doc.page.margins.bottom - 12;
      doc
        .font('Helvetica')
        .fontSize(8.5)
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
    .fontSize(8.5)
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
  ensureSpace(doc, subtitle ? 46 : 38);
  const left = doc.page.margins.left;
  const width = doc.page.width - doc.page.margins.left - doc.page.margins.right;

  doc.moveDown(0.35);
  doc
    .font('Helvetica-Bold')
    .fontSize(12)
    .fillColor(COLORS.textStrong)
    .text(title, left, doc.y, { width });
  if (subtitle) {
    doc
      .font('Helvetica')
      .fontSize(9)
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

function drawScoreGuide(doc: PDFKit.PDFDocument): void {
  drawSectionHeading(doc, 'How to read the risk scores');
  doc
    .font('Helvetica')
    .fontSize(9)
    .fillColor(COLORS.text)
    .text(
      '0–39: Monitor during routine checks. 40–74: Review the available evidence. 75–100: Prioritize for investigation. Scores help prioritize work; they do not prove wrongdoing.',
      doc.page.margins.left,
      doc.y,
      { width: doc.page.width - doc.page.margins.left - doc.page.margins.right }
    );
  doc.moveDown(0.35);
  doc
    .font('Helvetica')
    .fontSize(9)
    .fillColor(COLORS.textMuted)
    .text(
      'The final score combines available transaction, account behavior, and network model results. If a model is unavailable, the remaining scores are adjusted. Network patterns are separate warning signs and do not add to the model score.',
      doc.page.margins.left,
      doc.y,
      { width: doc.page.width - doc.page.margins.left - doc.page.margins.right }
    );
  doc.moveDown(0.5);
}

function formatFinding(finding: string): string {
  const match = /^\[(cycle|fan-in|fan-out|layered-chain|rapid-pass-through|high-velocity)\]\s*/.exec(finding);
  if (!match) return finding;
  return `${PATTERN_LABELS[match[1]!] ?? match[1]}: ${finding.slice(match[0].length)}`;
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
        .fontSize(8.5)
        .fillColor(COLORS.textMuted)
        .text(entry.label, x + 8, rowY + 6, { width: colWidth - 16, lineBreak: false });
      doc
        .font('Helvetica-Bold')
        .fontSize(10)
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
        .fontSize(9)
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
    doc.font('Helvetica').fontSize(8.5);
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
        .fontSize(8.5)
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
      `Status: ${statusLabel}   |   Review priority: ${formatPriority(item.priority)}   |   Risk score: ${formatScore(item.riskScore)}   |   Decision: ${formatVerdict(item.analystVerdict)}   |   Updated: ${formatTimestamp(item.updatedAt)}`,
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
      .fontSize(9)
      .fillColor(COLORS.textStrong)
      .text(`Accounts in this case (${item.accountIds.length}): `, left, doc.y + 4, {
        width,
        continued: true,
      })
      .font('Helvetica')
      .fillColor(COLORS.text)
      .text(item.accountIds.slice(0, 15).join(', ') + (item.accountIds.length > 15 ? ` and ${item.accountIds.length - 15} more` : ''));
  }

  if (item.findings.length) {
    doc
      .font('Helvetica-Bold')
      .fontSize(9)
      .fillColor(COLORS.textStrong)
      .text('What was flagged:', left, doc.y + 4, { width });
    for (const finding of item.findings.slice(0, 8)) {
      ensureSpace(doc, 14);
      doc
        .font('Helvetica')
        .fontSize(9)
        .fillColor(COLORS.text)
        .text(`• ${formatFinding(finding)}`, left + 8, doc.y + 1, { width: width - 8 });
    }
  }

  if (item.notes && item.notes.length > 0) {
    doc
      .font('Helvetica-Bold')
      .fontSize(9)
      .fillColor(COLORS.textStrong)
      .text(`Investigator Notes (${item.notes.length}):`, left, doc.y + 4, { width });
    for (const note of item.notes.slice(0, 10)) {
      ensureSpace(doc, 20);
      doc
        .font('Helvetica-Bold')
        .fontSize(8.5)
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
  const flaggedEdges = [...edges]
    .filter((e) => (e.riskAssessment.finalScore ?? 0) >= 40 || e.patternIds.length > 0)
    .sort((a, b) => (b.riskAssessment.finalScore ?? -1) - (a.riskAssessment.finalScore ?? -1));
  const totalVolume = edges.reduce((sum, e) => sum + Number(e.amount || 0), 0);

  return renderDocument((doc) => {
    drawHeaderBanner(
      doc,
      'Transaction Analysis Report',
      fileName,
      `Analysis ${analysisId}   |   Generated ${formatTimestamp(new Date())}`
    );

    drawSectionHeading(doc, 'In plain language');
    doc
      .font('Helvetica')
      .fontSize(9.5)
      .fillColor(COLORS.text)
      .text(
        `This file contains ${summary?.totalRows ?? edges.length} transactions. ${summary?.acceptedRows ?? 0} were accepted and ${summary?.rejectedRows ?? 0} were rejected. The analysis found ${summary?.nodeCount ?? 0} accounts linked by ${summary?.edgeCount ?? edges.length} transfers. ${flaggedEdges.length} transfers were flagged by a risk score or a network pattern. Flags are leads for review, not proof of wrongdoing.`,
        doc.page.margins.left,
        doc.y,
        { width: doc.page.width - doc.page.margins.left - doc.page.margins.right, lineGap: 2 }
      );
    doc.moveDown(0.45);
    drawScoreGuide(doc);

    drawSectionHeading(doc, 'Analysis summary');
    drawKeyValueGrid(
      doc,
      [
        { label: 'File analyzed', value: fileName },
        { label: 'Analysis date', value: formatTimestamp(createdAt ?? result.createdAt) },
        { label: 'Cases linked to this file', value: `${cases.length}` },
        { label: 'Total transfer amount', value: formatCurrency(totalVolume) },
        { label: 'Accounts and transfers', value: `${summary?.nodeCount ?? 0} accounts / ${summary?.edgeCount ?? 0} transfers` },
        { label: 'Accepted and rejected rows', value: `${summary?.acceptedRows ?? 0} accepted / ${summary?.rejectedRows ?? 0} rejected` },
        { label: 'Risk score results', value: `Priority review: ${alertCount} · Review: ${reviewCount} · Monitor: ${monitorCount}` },
        { label: 'Network patterns found', value: `${patterns.length}` },
      ],
      2
    );

    drawSectionHeading(
      doc,
      'Cases linked to this analysis',
      cases.length
        ? `${cases.length} investigation case(s) are connected to this file or its accounts.`
        : 'No investigation cases are linked to this file.'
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
          'Potential accounts for review are listed below. An investigator can create a case to record decisions and notes.',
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
            `Accounts to review: ${topRiskAccounts.map((a) => `${a.id} (score ${formatScore(a.riskScore)}, ${a.patternCount} network pattern(s))`).join(' · ')}`
          );
      }
      doc.moveDown(0.5);
    }

    drawSectionHeading(
      doc,
      'Network patterns found',
      `Patterns identified across ${summary?.edgeCount ?? edges.length} transfers`
    );

    const patternCounts = summary?.patternCounts ?? {};
    drawKeyValueGrid(
      doc,
      [
        { label: 'Circular transfers', value: `${patternCounts.cycle ?? 0}` },
        { label: 'Many senders, one receiver', value: `${patternCounts['fan-in'] ?? 0}` },
        { label: 'One sender, many receivers', value: `${patternCounts['fan-out'] ?? 0}` },
        { label: 'Multi-step transfer chains', value: `${patternCounts['layered-chain'] ?? 0}` },
        { label: 'Funds forwarded quickly', value: `${patternCounts['rapid-pass-through'] ?? 0}` },
        { label: 'Unusually frequent transfers', value: `${patternCounts['high-velocity'] ?? 0}` },
      ],
      3
    );

    if (patterns.length > 0) {
      drawTable(
        doc,
        [
          { header: 'Pattern', width: 125 },
          { header: 'Priority', width: 54 },
          { header: 'What was found', width: 174 },
          { header: 'Accounts', width: 90 },
          { header: 'Transfers', width: 68 },
        ],
        patterns.slice(0, 40).map((p) => [
          PATTERN_LABELS[p.pattern] ?? p.pattern,
          p.severity === 'high' ? 'High' : 'Review',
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
      'Accounts to review',
      `Up to 40 highest-scoring accounts, out of ${accounts.length} accounts linked to findings`
    );

    if (accounts.length > 0) {
      const sortedAccounts = [...accounts].sort(
        (a, b) => (b.riskScore ?? -1) - (a.riskScore ?? -1) || b.patternCount - a.patternCount
      );
      drawTable(
        doc,
        [
          { header: 'Account ID', width: 95 },
          { header: 'Received / sent', width: 68 },
          { header: 'Amount received', width: 72, align: 'right' },
          { header: 'Amount sent', width: 72, align: 'right' },
          { header: 'Average score', width: 66, align: 'right' },
          { header: 'Model scores', width: 114 },
          { header: 'Patterns', width: 24, align: 'right' },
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
        .text('No accounts met the review threshold or appeared in a network pattern.');
      doc.moveDown(0.5);
    }

    drawSectionHeading(
      doc,
      'Transfers to review',
      `Up to 40 highest-scoring or pattern-linked transfers, out of ${edges.length} total`
    );

    if (flaggedEdges.length > 0) {
      drawTable(
        doc,
        [
          { header: 'Transaction ID', width: 68 },
          { header: 'Sender to receiver', width: 100 },
          { header: 'Amount', width: 58, align: 'right' },
          { header: 'Risk score', width: 58 },
          { header: 'Model scores', width: 107 },
          { header: 'Why it was flagged', width: 120 },
        ],
        flaggedEdges.slice(0, 40).map((edge) => [
          edge.transactionId,
          `${edge.source} -> ${edge.target}`,
          formatCurrency(edge.amount),
          `${formatScore(edge.riskAssessment.finalScore)}\n${formatRiskCategory(edge.riskAssessment.category)}`,
          formatComponentScores(edge.riskAssessment.componentScores),
          (edge.riskAssessment.reasons ?? []).slice(0, 2).map(formatFinding).join('; ') || 'See network pattern details',
        ])
      );
    } else {
      doc
        .font('Helvetica')
        .fontSize(8.5)
        .fillColor(COLORS.textMuted)
        .text('No transfers reached the review score range or matched a network pattern.');
      doc.moveDown(0.5);
    }

    if (validationErrors.length > 0) {
      drawSectionHeading(
        doc,
        'Rows not accepted',
        `${validationErrors.length} row(s) were excluded because of data issues`
      );
      drawTable(
        doc,
        [
          { header: 'Row #', width: 45, align: 'right' },
          { header: 'Transaction ID', width: 110 },
          { header: 'Why the row was rejected', width: 356 },
        ],
        validationErrors.slice(0, 50).map((err) => [
          String(err.rowNumber),
          err.transactionId ?? '—',
          err.errors.join(' '),
        ])
      );
    }

    drawSectionHeading(doc, 'Important notes');
    const notes = [
      'Transaction scores assess payment details. Behavior scores look for unusual account activity. Network scores assess links between accounts.',
      'A missing model score is excluded from the final score. Network patterns are separate evidence and do not change that score.',
      ...(result.interpretation?.some((line) => line.toLowerCase().includes('timestamp') && line.toLowerCase().includes('utc'))
        ? ['Timestamps without a time-zone offset were treated as UTC.']
        : []),
    ];
    for (const line of notes) {
      ensureSpace(doc, 18);
      doc
        .font('Helvetica')
        .fontSize(9)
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
      'Investigation Case Report',
      investigationCase.title,
      `Case ${investigationCase.id}   |   Generated ${formatTimestamp(new Date())}`
    );

    drawSectionHeading(doc, 'In plain language');
    doc
      .font('Helvetica')
      .fontSize(9.5)
      .fillColor(COLORS.text)
      .text(
        `This case covers ${transactions.length} transaction(s) involving ${investigationCase.accountIds.length} account(s), totaling ${formatCurrency(totalVolume)}. The case score is ${formatScore(investigationCase.riskScore)}. Treat model scores and network patterns as investigative leads; confirm them against source records before making a decision.`,
        doc.page.margins.left,
        doc.y,
        { width: doc.page.width - doc.page.margins.left - doc.page.margins.right, lineGap: 2 }
      );
    doc.moveDown(0.45);
    drawScoreGuide(doc);

    drawSectionHeading(doc, 'Case summary');
    drawKeyValueGrid(
      doc,
      [
        { label: 'Case ID', value: investigationCase.id },
        { label: 'Review priority', value: formatPriority(investigationCase.priority) },
        { label: 'Case status', value: CASE_STATUS_LABELS[investigationCase.status] ?? investigationCase.status.replaceAll('_', ' ') },
        { label: 'Investigator decision', value: formatVerdict(investigationCase.analystVerdict) },
        { label: 'Case risk score', value: formatScore(investigationCase.riskScore) },
        { label: 'Transactions and total amount', value: `${transactions.length} · ${formatCurrency(totalVolume)}` },
        { label: 'Accounts involved', value: `${investigationCase.accountIds.length}` },
        { label: 'Source file', value: analysis ? analysis.fileName : 'Live transaction records' },
      ],
      2
    );

    if (investigationCase.summary) {
      drawSectionHeading(doc, 'Case description');
      doc
        .font('Helvetica')
        .fontSize(9)
        .fillColor(COLORS.text)
        .text(investigationCase.summary, doc.page.margins.left, doc.y, {
          width: doc.page.width - doc.page.margins.left - doc.page.margins.right,
        });
      doc.moveDown(0.5);
    }

    drawSectionHeading(doc, 'Accounts and findings');
    doc
      .font('Helvetica-Bold')
      .fontSize(8.5)
      .fillColor(COLORS.textStrong)
      .text('Accounts in this case:', doc.page.margins.left, doc.y);
    doc
      .font('Helvetica')
      .fontSize(8.5)
      .fillColor(COLORS.text)
      .text(
        investigationCase.accountIds.length
          ? investigationCase.accountIds.slice(0, 30).join(', ') + (investigationCase.accountIds.length > 30 ? ` and ${investigationCase.accountIds.length - 30} more` : '')
          : 'None specified',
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
        .text('What was flagged:', doc.page.margins.left, doc.y);
      for (const finding of investigationCase.findings) {
        ensureSpace(doc, 16);
        doc
          .font('Helvetica')
          .fontSize(8)
          .fillColor(COLORS.text)
          .text(`• ${formatFinding(finding)}`, doc.page.margins.left + 8, doc.y + 2, {
            width: doc.page.width - doc.page.margins.left - doc.page.margins.right - 8,
          });
      }
      doc.moveDown(0.5);
    }

    drawSectionHeading(
      doc,
      'Transactions in this case',
      `${transactions.length} transaction record(s)`
    );

    if (transactions.length > 0) {
      drawTable(
        doc,
        [
          { header: 'Transaction ID', width: 78 },
          { header: 'Sender to receiver', width: 110 },
          { header: 'Amount', width: 64, align: 'right' },
          { header: 'Date and time', width: 86 },
          { header: 'Risk score', width: 70 },
          { header: 'Model scores', width: 103 },
        ],
        transactions.slice(0, 60).map((tx) => [
          tx.id,
          `${tx.senderAccountId} -> ${tx.receiverAccountId}`,
          formatCurrency(tx.amount, tx.currency),
          formatTimestamp(tx.timestamp),
          `${formatScore(tx.riskAssessment?.finalScore)}\n${formatRiskCategory(tx.riskAssessment?.category)}`,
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

    drawSectionHeading(doc, 'Investigator notes', `${notes.length} note(s)`);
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

