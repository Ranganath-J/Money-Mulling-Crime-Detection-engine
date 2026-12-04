export type RiskCategory = 'Monitor' | 'Review' | 'Investigation Alert'

export interface ComponentScores {
  [componentName: string]: number | null | undefined
}

export interface RiskAssessment {
  status?: 'available' | 'partial' | 'unavailable'
  finalScore?: number | null
  category?: RiskCategory | string
  componentScores?: ComponentScores
  graphFindings?: string[]
  reasons?: string[]
  modelVersion?: string
  ruleVersion?: string
}

export interface Transaction {
  id: string
  senderAccountId: string
  receiverAccountId: string
  amount: number
  currency?: string
  timestamp: string
  channel?: string
  riskAssessment?: RiskAssessment
  caseId?: string | null
  status?: string
}

export interface GraphNode {
  id: string
  label?: string
  attributes?: Record<string, unknown>
}

export interface GraphEdge {
  id: string
  source: string
  target: string
  transactionId?: string
  amount?: number
  timestamp?: string
  attributes?: Record<string, unknown>
}

export type DetectionPattern =
  | 'cycle'
  | 'fan-in'
  | 'fan-out'
  | 'layered-chain'
  | 'rapid-pass-through'
  | string

export interface Detection {
  id: string
  pattern: DetectionPattern
  description?: string
  evidence?: Record<string, unknown>
  nodeIds?: string[]
  edgeIds?: string[]
}

export interface AccountNetwork {
  nodes: GraphNode[]
  edges: GraphEdge[]
  detections?: Detection[]
}

export type CaseStatus =
  | 'open'
  | 'in_review'
  | 'escalated'
  | 'closed_confirmed'
  | 'closed_false_positive'

export interface InvestigationCaseNote {
  id: string
  caseId: string
  author: string
  note: string
  createdAt: string
}

export interface InvestigationCase {
  id: string
  title: string
  status: CaseStatus
  priority: RiskCategory
  riskScore: number | null
  analysisId: string | null
  analysisFileName?: string | null
  accountIds: string[]
  transactionIds: string[]
  findings: string[]
  summary: string
  analystVerdict: string
  createdAt: string
  updatedAt: string
  noteCount?: number
}

export interface CaseCounts {
  total: number
  open: number
  inReview: number
  escalated: number
  closedConfirmed: number
  closedFalsePositive: number
}

export interface CaseListResponse {
  cases: InvestigationCase[]
  counts: CaseCounts
}

export interface CaseDetailResponse {
  case: InvestigationCase
  transactions: Transaction[]
  notes: InvestigationCaseNote[]
  analysis: {
    id: string
    fileName: string
    status: string
    summary: CsvAnalysisSummary | null
  } | null
}

export interface AnalyticsEvaluationModel {
  model_name: string
  model_version: string
  status: string
  sample_count: number
  positive_count: number
  negative_count: number
  precision: number | null
  recall: number | null
  f1: number | null
  roc_auc: number | null
  pr_auc: number | null
  false_positive_rate: number | null
  brier_score?: number | null
  ece?: number | null
  latency_p50_ms: number | null
  latency_p95_ms: number | null
  notes?: string | null
}

export interface GnnDepthAblationRow {
  num_layers: number
  receptive_field_hops?: number
  precision: number
  recall: number
  f1: number
  roc_auc: number
  pr_auc: number
  brier_score: number
  latency_p50_ms: number | null
  latency_p95_ms: number | null
  per_pattern_recall?: Record<string, number | null>
}

export interface GnnLevelAblationRow {
  level_config: string
  precision: number
  recall: number
  f1: number
  roc_auc: number
  pr_auc: number
  brier_score: number
}

export interface AnalyticsEvaluationReport {
  status: string
  timestamp: string
  dataset_seed: number
  split: string
  feature_schema_version: string
  models_evaluated: Record<string, AnalyticsEvaluationModel>
  comparison_summary?: {
    models_evaluated_count?: number
    total_models_registered?: number
    evaluation_configuration?: {
      explanation_coverage?: number | null
      gnn_depth_ablation?: GnnDepthAblationRow[]
      gnn_level_ablation?: GnnLevelAblationRow[]
      per_pattern_recall?: Record<string, Record<string, number | null>>
      weight_sensitivity?: Array<{ config: string; f1: number; roc_auc: number; pr_auc: number; brier_score: number }>
    }
  }
}

export interface AnalyticsResponse {
  overview: {
    totalTransactions: number
    totalVolume: number
    avgRiskScore: number | null
    monitorCount: number
    reviewCount: number
    alertCount: number
    unscoredCount: number
    totalAnalyses: number
    succeededAnalyses: number
    totalCases: number
    openCases: number
    confirmedCases: number
  }
  scoreDistribution: Array<{ range: string; count: number }>
  channelBreakdown: Array<{
    channel: string
    count: number
    totalAmount: number
    avgRiskScore: number | null
    alertCount: number
  }>
  dailyVolume: Array<{
    date: string
    count: number
    alertCount: number
    reviewCount: number
    monitorCount: number
    totalAmount: number
    avgRiskScore: number | null
  }>
  modelTelemetry: Array<{
    id: string
    label: string
    scoredCount: number
    availabilityRate: number
    avgScore: number | null
  }>
  patternBreakdown: Record<string, number>
  caseMetrics: Record<string, number>
  aiHealth: { status: string; models?: Record<string, { status?: string }> } | null
  aiEvaluation: AnalyticsEvaluationReport | null
}

export interface DashboardSummary {
  totalTransactions: number
  monitorCount: number
  reviewCount: number
  alertCount: number
  recentTransactions: Transaction[]
}

export interface ServiceStatus {
  backend: string
  database: string
  aiService: string
  models?: Record<string, { status?: string }>
}

export type AnalysisStatus = 'queued' | 'processing' | 'succeeded' | 'failed'

export interface CsvAnalysisSummary {
  totalRows: number
  acceptedRows: number
  rejectedRows: number
  nodeCount: number
  edgeCount: number
  patternCounts: Record<string, number>
  scoredTransactionCount: number
  unscoredTransactionCount: number
}

export interface CsvValidationError {
  rowNumber: number
  transactionId?: string
  errors: string[]
}

export interface CsvAnalysis {
  id: string
  fileName: string
  status: AnalysisStatus
  totalRows: number
  processedRows: number
  acceptedRows: number
  rejectedRows: number
  summary: CsvAnalysisSummary | null
  thresholds?: Record<string, number>
  processingStats?: {
    rowsProcessed: number
    aiModelErrors: number
    warnings: string[]
  } | null
  validationErrors?: CsvValidationError[]
  interpretation?: string[]
  error?: string | null
  createdAt?: string
  updatedAt?: string
}

export type AnalysisPatternType =
  | 'cycle'
  | 'fan-in'
  | 'fan-out'
  | 'layered-chain'
  | 'rapid-pass-through'
  | 'high-velocity'

export interface AnalysisPatternFinding {
  id: string
  pattern: AnalysisPatternType
  severity: 'medium' | 'high'
  description: string
  accountIds: string[]
  edgeIds: string[]
  evidence: Record<string, unknown>
}

export interface AnalysisGraphNode {
  id: string
  inDegree: number
  outDegree: number
  transactionCount: number
  incomingAmount: number
  outgoingAmount: number
  patternCount: number
  riskScore: number | null
  componentScores: ComponentScores
  patternIds?: string[]
}

export interface AnalysisGraphEdge {
  id: string
  source: string
  target: string
  transactionId: string
  amount: number
  timestamp: string
  sourceTimestamp: string
  riskAssessment: RiskAssessment
  patternIds: string[]
}

export interface AnalysisGraphResponse {
  nodes: AnalysisGraphNode[]
  edges: AnalysisGraphEdge[]
  totalNodes: number
  totalEdges: number
  limit: number
  offset: number
}

export interface AnalysisAccount extends AnalysisGraphNode {
  patternIds: string[]
}
