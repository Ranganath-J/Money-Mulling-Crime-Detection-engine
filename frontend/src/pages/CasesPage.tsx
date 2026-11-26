import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from 'react'
import { MetricCard } from '../components/MetricCard'
import { PageHeader } from '../components/PageHeader'
import { Panel } from '../components/Panel'
import { StateNotice } from '../components/StateNotice'
import { TransactionTable } from '../components/TransactionTable'
import { apiDownloadBlob, apiRequest } from '../lib/apiClient'
import type {
  CaseCounts,
  CaseDetailResponse,
  CaseListResponse,
  CaseStatus,
  CsvAnalysis,
  InvestigationCase,
  RiskCategory,
} from '../types/api'

type SortField = 'id' | 'riskScore' | 'updatedAt' | 'status'
type SortDirection = 'ascending' | 'descending'

const STATUS_LABELS: Record<CaseStatus, string> = {
  open: 'Open',
  in_review: 'In Review',
  escalated: 'Escalated',
  closed_confirmed: 'Confirmed Muling',
  closed_false_positive: 'False Positive',
}

const VERDICT_OPTIONS = [
  { value: 'pending', label: 'Pending Review' },
  { value: 'confirmed_muling', label: 'Confirmed Money Muling' },
  { value: 'suspicious_requires_sar', label: 'Escalated · SAR Recommended' },
  { value: 'false_positive', label: 'Cleared · False Positive' },
]

function priorityClass(priority: string): string {
  if (priority === 'Investigation Alert') return 'risk-alert'
  if (priority === 'Review') return 'risk-review'
  return 'risk-monitor'
}

export function CasesPage() {
  const [cases, setCases] = useState<InvestigationCase[]>([])
  const [counts, setCounts] = useState<CaseCounts | null>(null)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [detail, setDetail] = useState<CaseDetailResponse | null>(null)
  const [analyses, setAnalyses] = useState<CsvAnalysis[]>([])

  const [statusFilter, setStatusFilter] = useState<string>('all')
  const [priorityFilter, setPriorityFilter] = useState<string>('all')
  const [search, setSearch] = useState('')
  const [sortField, setSortField] = useState<SortField>('updatedAt')
  const [sortDirection, setSortDirection] = useState<SortDirection>('descending')
  const [statusAnnouncement, setStatusAnnouncement] = useState('')

  const [isLoading, setIsLoading] = useState(true)
  const [isGenerating, setIsGenerating] = useState(false)
  const [isSavingCase, setIsSavingCase] = useState(false)
  const [isDeletingCase, setIsDeletingCase] = useState(false)
  const [isAddingNote, setIsAddingNote] = useState(false)
  const [isExportingPdf, setIsExportingPdf] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  // Editable fields for the selected case
  const [editStatus, setEditStatus] = useState<CaseStatus>('open')
  const [editPriority, setEditPriority] = useState<RiskCategory>('Review')
  const [editVerdict, setEditVerdict] = useState('pending')
  const [editSummary, setEditSummary] = useState('')
  const [noteAuthor, setNoteAuthor] = useState('')
  const [noteText, setNoteText] = useState('')

  // New case dialog fields
  const dialogRef = useRef<HTMLDialogElement>(null)
  const [newTitle, setNewTitle] = useState('')
  const [newPriority, setNewPriority] = useState<RiskCategory>('Investigation Alert')
  const [newAnalysisId, setNewAnalysisId] = useState('')
  const [newAccountsText, setNewAccountsText] = useState('')
  const [newTxIdsText, setNewTxIdsText] = useState('')
  const [newSummary, setNewSummary] = useState('')
  const [newInitialNote, setNewInitialNote] = useState('')
  const [isSubmittingNew, setIsSubmittingNew] = useState(false)

  const loadCases = useCallback(async (preferredId?: string | null) => {
    try {
      const response = await apiRequest<CaseListResponse>('/cases')
      setCases(response.cases)
      setCounts(response.counts)
      setError(null)
      setSelectedId((prev) => {
        const target = preferredId ?? prev
        if (target && response.cases.some((c) => c.id === target)) return target
        return response.cases[0]?.id ?? null
      })
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Investigation cases could not be loaded.')
    } finally {
      setIsLoading(false)
    }
  }, [])

  useEffect(() => {
    let active = true
    void apiRequest<CaseListResponse>('/cases')
      .then((response) => {
        if (!active) return
        setCases(response.cases)
        setCounts(response.counts)
        setError(null)
        setSelectedId((prev) => {
          if (prev && response.cases.some((c) => c.id === prev)) return prev
          return response.cases[0]?.id ?? null
        })
      })
      .catch((cause: unknown) => {
        if (active) setError(cause instanceof Error ? cause.message : 'Investigation cases could not be loaded.')
      })
      .finally(() => {
        if (active) setIsLoading(false)
      })
    void apiRequest<{ analyses: CsvAnalysis[] }>('/analysis?limit=20')
      .then((res) => {
        if (active) setAnalyses(res.analyses.filter((a) => a.status === 'succeeded'))
      })
      .catch(() => {
        // Non-critical for initial cases view.
      })
    return () => {
      active = false
    }
  }, [])

  const filteredAndSortedCases = useMemo(() => {
    const query = search.trim().toLowerCase()
    const filtered = cases.filter((item) => {
      if (statusFilter !== 'all' && item.status !== statusFilter) return false
      if (priorityFilter !== 'all' && item.priority !== priorityFilter) return false
      if (!query) return true
      return (
        item.id.toLowerCase().includes(query)
        || item.title.toLowerCase().includes(query)
        || item.summary.toLowerCase().includes(query)
        || item.accountIds.some((acc) => acc.toLowerCase().includes(query))
        || item.transactionIds.some((tx) => tx.toLowerCase().includes(query))
      )
    })

    const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' })
    const factor = sortDirection === 'ascending' ? 1 : -1

    return [...filtered].sort((a, b) => {
      if (sortField === 'riskScore') {
        return factor * ((a.riskScore ?? -1) - (b.riskScore ?? -1))
      }
      if (sortField === 'updatedAt') {
        return factor * (Date.parse(a.updatedAt) - Date.parse(b.updatedAt))
      }
      if (sortField === 'status') {
        return factor * collator.compare(a.status, b.status)
      }
      return factor * collator.compare(a.id, b.id)
    })
  }, [cases, statusFilter, priorityFilter, search, sortField, sortDirection])

  const effectiveSelectedId = useMemo(() => {
    if (selectedId && filteredAndSortedCases.some((c) => c.id === selectedId)) {
      return selectedId
    }
    return filteredAndSortedCases[0]?.id ?? null
  }, [filteredAndSortedCases, selectedId])

  useEffect(() => {
    if (!effectiveSelectedId) return
    let active = true
    void apiRequest<CaseDetailResponse>(`/cases/${effectiveSelectedId}`)
      .then((data) => {
        if (!active) return
        setDetail(data)
        setEditStatus(data.case.status)
        setEditPriority(data.case.priority)
        setEditVerdict(data.case.analystVerdict)
        setEditSummary(data.case.summary)
      })
      .catch((cause: unknown) => {
        if (active) setError(cause instanceof Error ? cause.message : 'Case details could not be loaded.')
      })
    return () => {
      active = false
    }
  }, [effectiveSelectedId])

  const activeDetail = effectiveSelectedId && detail?.case.id === effectiveSelectedId ? detail : null
  const isLoadingDetail = Boolean(effectiveSelectedId) && !activeDetail

  const toggleSort = (field: SortField, label: string) => {
    const nextDirection: SortDirection =
      sortField === field && sortDirection === 'ascending' ? 'descending' : 'ascending'
    setSortField(field)
    setSortDirection(nextDirection)
    setStatusAnnouncement(`Sorted by ${label}, ${nextDirection}, ${filteredAndSortedCases.length} cases`)
  }

  const generateFromAlerts = async () => {
    setError(null)
    setNotice(null)
    setIsGenerating(true)
    try {
      const response = await apiRequest<{ createdCount: number; cases: InvestigationCase[] }>('/cases/auto-generate', {
        method: 'POST',
      })
      if (response.createdCount > 0) {
        setNotice(`Generated ${response.createdCount} investigation case(s) from unreviewed network analyses and high-risk alerts.`)
        await loadCases(response.cases[0]?.id)
      } else {
        setNotice('All high-risk analyses and alert clusters already have associated investigation cases.')
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not generate cases from alerts.')
    } finally {
      setIsGenerating(false)
    }
  }

  const saveCaseUpdates = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    if (!activeDetail) return
    setError(null)
    setNotice(null)
    setIsSavingCase(true)
    try {
      const response = await apiRequest<{ case: InvestigationCase }>(`/cases/${activeDetail.case.id}`, {
        method: 'PATCH',
        body: JSON.stringify({
          status: editStatus,
          priority: editPriority,
          analystVerdict: editVerdict,
          summary: editSummary,
        }),
      })
      setDetail((prev) => (prev ? { ...prev, case: response.case } : prev))
      setNotice(`Case ${response.case.id} updated (${STATUS_LABELS[response.case.status]}).`)
      setStatusAnnouncement(`Saved updates to case ${response.case.id}`)
      await loadCases(response.case.id)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Case updates could not be saved.')
    } finally {
      setIsSavingCase(false)
    }
  }

  const submitNote = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    if (!activeDetail || !noteText.trim()) return
    setError(null)
    setIsAddingNote(true)
    try {
      await apiRequest(`/cases/${activeDetail.case.id}/notes`, {
        method: 'POST',
        body: JSON.stringify({
          author: noteAuthor.trim() || 'Investigator',
          note: noteText.trim(),
        }),
      })
      setNoteText('')
      const refreshed = await apiRequest<CaseDetailResponse>(`/cases/${activeDetail.case.id}`)
      setDetail(refreshed)
      setStatusAnnouncement(`Added note to case ${activeDetail.case.id}`)
      await loadCases(activeDetail.case.id)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Investigation note could not be added.')
    } finally {
      setIsAddingNote(false)
    }
  }

  const deleteCurrentCase = async () => {
    if (!activeDetail) return
    setError(null)
    setNotice(null)
    setIsDeletingCase(true)
    try {
      const removedId = activeDetail.case.id
      await apiRequest(`/cases/${removedId}`, { method: 'DELETE' })
      setNotice(`Removed investigation case ${removedId}.`)
      setStatusAnnouncement(`Removed case ${removedId}`)
      await loadCases(null)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Investigation case could not be removed.')
    } finally {
      setIsDeletingCase(false)
    }
  }

  const downloadCasePdf = async () => {
    if (!activeDetail) return
    setError(null)
    setIsExportingPdf(true)
    try {
      const { blob, fileName } = await apiDownloadBlob(`/cases/${activeDetail.case.id}/export/pdf`)
      const url = URL.createObjectURL(blob)
      const anchor = document.createElement('a')
      anchor.href = url
      anchor.download = fileName ?? `${activeDetail.case.id}.pdf`
      anchor.click()
      URL.revokeObjectURL(url)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Case PDF report could not be downloaded.')
    } finally {
      setIsExportingPdf(false)
    }
  }

  const createNewCase = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    if (!newTitle.trim()) return
    setError(null)
    setIsSubmittingNew(true)
    try {
      const accountIds = newAccountsText
        .split(/[\s,]+/)
        .map((s) => s.trim())
        .filter(Boolean)
      const transactionIds = newTxIdsText
        .split(/[\s,]+/)
        .map((s) => s.trim())
        .filter(Boolean)

      const response = await apiRequest<{ case: InvestigationCase }>('/cases', {
        method: 'POST',
        body: JSON.stringify({
          title: newTitle.trim(),
          priority: newPriority,
          analysisId: newAnalysisId || null,
          accountIds,
          transactionIds,
          summary: newSummary.trim(),
          initialNote: newInitialNote.trim() || undefined,
        }),
      })
      dialogRef.current?.close()
      setNewTitle('')
      setNewAnalysisId('')
      setNewAccountsText('')
      setNewTxIdsText('')
      setNewSummary('')
      setNewInitialNote('')
      setNotice(`Created investigation case ${response.case.id}.`)
      await loadCases(response.case.id)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not create investigation case.')
    } finally {
      setIsSubmittingNew(false)
    }
  }

  return (
    <>
      <PageHeader
        title="Investigation Cases"
        description="Manage flagged money-muling investigations, review linked transaction evidence, record analyst verdicts, and export PDF case dossiers."
      />

      <div aria-live="polite" className="visually-hidden" role="status">
        {statusAnnouncement}
      </div>

      {error && <StateNotice title="Case operation needs attention" description={error} variant="error" />}
      {notice && !error && <StateNotice title="Investigation cases updated" description={notice} />}

      <div aria-label="Investigation case summary" className="metric-grid">
        <MetricCard label="Total cases" value={counts?.total} note="All tracked investigation dossiers" />
        <MetricCard label="Open & in review" marker="review" value={counts ? counts.open + counts.inReview : undefined} note="Active analyst triage queue" />
        <MetricCard label="Escalated" marker="alert" value={counts?.escalated} note="Awaiting compliance / SAR review" />
        <MetricCard label="Confirmed muling" marker="monitor" value={counts?.closedConfirmed} note="Verified illicit flow cases" />
      </div>

      <section aria-label="Case controls and filters" className="cases-toolbar">
        <div className="cases-filter-group">
          <label htmlFor="cases-search">
            Search cases
            <input
              autoComplete="off"
              id="cases-search"
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Case ID, account, or title"
              value={search}
            />
          </label>
          <label htmlFor="cases-status-filter">
            Status
            <select id="cases-status-filter" onChange={(e) => setStatusFilter(e.target.value)} value={statusFilter}>
              <option value="all">All statuses</option>
              {Object.entries(STATUS_LABELS).map(([value, label]) => (
                <option key={value} value={value}>{label}</option>
              ))}
            </select>
          </label>
          <label htmlFor="cases-priority-filter">
            Priority
            <select id="cases-priority-filter" onChange={(e) => setPriorityFilter(e.target.value)} value={priorityFilter}>
              <option value="all">All priorities</option>
              <option value="Investigation Alert">Investigation Alert</option>
              <option value="Review">Review</option>
              <option value="Monitor">Monitor</option>
            </select>
          </label>
        </div>

        <div className="cases-action-group">
          <button
            className="secondary-button"
            disabled={isGenerating}
            onClick={() => void generateFromAlerts()}
            type="button"
          >
            {isGenerating ? 'Scanning alerts…' : 'Generate Cases from Flagged Alerts'}
          </button>
          <button
            className="primary-button"
            onClick={() => dialogRef.current?.showModal()}
            type="button"
          >
            New Case
          </button>
        </div>
      </section>

      <div className="cases-workspace-grid">
        <Panel
          title="Case queue"
          subtitle={`${filteredAndSortedCases.length} matching case(s) · select a row to inspect evidence`}
        >
          {isLoading ? (
            <div className="panel-body"><p className="state-description">Loading investigation cases…</p></div>
          ) : filteredAndSortedCases.length === 0 ? (
            <div className="panel-body">
              <p className="state-description">
                No investigation cases match the current filters. Click “Generate Cases from Flagged Alerts” to import high-risk alerts and completed network analyses, or create a new case manually.
              </p>
            </div>
          ) : (
            <div aria-labelledby="cases-table-caption" className="table-scroll" role="region" tabIndex={0}>
              <table className="data-table">
                <caption className="visually-hidden" id="cases-table-caption">
                  Investigation cases queue
                </caption>
                <thead>
                  <tr>
                    <th aria-sort={sortField === 'id' ? sortDirection : undefined} scope="col">
                      <button className="table-sort-button" onClick={() => toggleSort('id', 'Case ID')} type="button">
                        Case
                      </button>
                    </th>
                    <th aria-sort={sortField === 'status' ? sortDirection : undefined} scope="col">
                      <button className="table-sort-button" onClick={() => toggleSort('status', 'Status')} type="button">
                        Status
                      </button>
                    </th>
                    <th aria-sort={sortField === 'riskScore' ? sortDirection : undefined} scope="col">
                      <button className="table-sort-button" onClick={() => toggleSort('riskScore', 'Risk score')} type="button">
                        Risk
                      </button>
                    </th>
                    <th scope="col">Scope</th>
                    <th aria-sort={sortField === 'updatedAt' ? sortDirection : undefined} scope="col">
                      <button className="table-sort-button" onClick={() => toggleSort('updatedAt', 'Updated')} type="button">
                        Updated
                      </button>
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {filteredAndSortedCases.map((item) => {
                    const isSelected = item.id === effectiveSelectedId
                    return (
                      <tr className={isSelected ? 'is-selected-row' : undefined} key={item.id}>
                        <td className="case-id-cell">
                          <button
                            className="table-link"
                            onClick={() => setSelectedId(item.id)}
                            type="button"
                          >
                            {item.id}
                          </button>
                          <span className="table-secondary case-title-wrap">{item.title}</span>
                        </td>
                        <td>
                          <span className={`case-status-pill status-${item.status}`}>
                            {STATUS_LABELS[item.status] ?? item.status}
                          </span>
                        </td>
                        <td>
                          <span className={`risk-pill ${priorityClass(item.priority)}`}>{item.priority}</span>
                          <span className="table-secondary">
                            {item.riskScore == null ? 'Score N/A' : `${item.riskScore.toFixed(1)} / 100`}
                          </span>
                        </td>
                        <td>
                          <span>{item.accountIds.length} accounts</span>
                          <span className="table-secondary">
                            {item.transactionIds.length} tx · {item.noteCount ?? 0} notes
                          </span>
                        </td>
                        <td>{new Date(item.updatedAt).toLocaleDateString()}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          )}
        </Panel>

        <Panel
          title={activeDetail ? `${activeDetail.case.id} · Dossier` : 'Case dossier'}
          subtitle={activeDetail ? activeDetail.case.title : 'Select a case from the queue to inspect and update its investigation'}
        >
          {isLoadingDetail ? (
            <div className="panel-body"><p className="state-description">Loading case dossier…</p></div>
          ) : !activeDetail ? (
            <div className="panel-body">
              <p className="state-description">Select an investigation case on the left to review its evidence, update status, or export a PDF report.</p>
            </div>
          ) : (
            <div className="panel-body case-detail-stack">
              <div className="case-detail-header-actions">
                <div>
                  <span className={`risk-pill ${priorityClass(activeDetail.case.priority)}`}>{activeDetail.case.priority}</span>{' '}
                  <span className={`case-status-pill status-${activeDetail.case.status}`}>
                    {STATUS_LABELS[activeDetail.case.status] ?? activeDetail.case.status}
                  </span>
                  {activeDetail.analysis && (
                    <span className="table-secondary">Linked dataset: {activeDetail.analysis.fileName}</span>
                  )}
                </div>
                <div className="analysis-export-actions">
                  <button
                    className="primary-button"
                    disabled={isExportingPdf}
                    onClick={() => void downloadCasePdf()}
                    type="button"
                  >
                    {isExportingPdf ? 'Generating PDF…' : 'Download Case PDF'}
                  </button>
                  <button
                    className="secondary-button"
                    disabled={isDeletingCase}
                    onClick={() => void deleteCurrentCase()}
                    type="button"
                  >
                    {isDeletingCase ? 'Removing…' : 'Remove Case'}
                  </button>
                </div>
              </div>

              <form className="case-edit-form" onSubmit={(e) => void saveCaseUpdates(e)}>
                <div className="case-form-row">
                  <label htmlFor="edit-case-status">
                    Workflow status
                    <select
                      id="edit-case-status"
                      onChange={(e) => setEditStatus(e.target.value as CaseStatus)}
                      value={editStatus}
                    >
                      {Object.entries(STATUS_LABELS).map(([value, label]) => (
                        <option key={value} value={value}>{label}</option>
                      ))}
                    </select>
                  </label>
                  <label htmlFor="edit-case-priority">
                    Priority band
                    <select
                      id="edit-case-priority"
                      onChange={(e) => setEditPriority(e.target.value as RiskCategory)}
                      value={editPriority}
                    >
                      <option value="Investigation Alert">Investigation Alert</option>
                      <option value="Review">Review</option>
                      <option value="Monitor">Monitor</option>
                    </select>
                  </label>
                  <label htmlFor="edit-case-verdict">
                    Analyst verdict
                    <select
                      id="edit-case-verdict"
                      onChange={(e) => setEditVerdict(e.target.value)}
                      value={editVerdict}
                    >
                      {VERDICT_OPTIONS.map((opt) => (
                        <option key={opt.value} value={opt.value}>{opt.label}</option>
                      ))}
                    </select>
                  </label>
                </div>

                <label htmlFor="edit-case-summary">
                  Case summary
                  <textarea
                    id="edit-case-summary"
                    onChange={(e) => setEditSummary(e.target.value)}
                    rows={3}
                    value={editSummary}
                  />
                </label>

                <div className="case-form-actions">
                  <button className="secondary-button" disabled={isSavingCase} type="submit">
                    {isSavingCase ? 'Saving…' : 'Save Case Assessment'}
                  </button>
                </div>
              </form>

              <div className="case-sub-section">
                <h3>Involved accounts ({activeDetail.case.accountIds.length})</h3>
                {activeDetail.case.accountIds.length ? (
                  <div className="account-chip-list">
                    {activeDetail.case.accountIds.map((acc) => (
                      <span className="account-chip" key={acc}>{acc}</span>
                    ))}
                  </div>
                ) : (
                  <p className="state-description">No account IDs linked yet.</p>
                )}
              </div>

              {activeDetail.case.findings.length > 0 && (
                <div className="case-sub-section">
                  <h3>Detected patterns & model findings</h3>
                  <ul className="case-findings-list">
                    {activeDetail.case.findings.map((finding) => (
                      <li key={finding}>{finding}</li>
                    ))}
                  </ul>
                </div>
              )}

              <div className="case-sub-section">
                <h3>Investigator notes ({activeDetail.notes.length})</h3>
                <form className="case-note-form" onSubmit={(e) => void submitNote(e)}>
                  <div className="case-note-inputs">
                    <label htmlFor="note-author">
                      Analyst
                      <input
                        id="note-author"
                        maxLength={100}
                        onChange={(e) => setNoteAuthor(e.target.value)}
                        placeholder="Analyst name"
                        required
                        value={noteAuthor}
                      />
                    </label>
                    <label htmlFor="note-body">
                      Investigation note
                      <input
                        id="note-body"
                        maxLength={2000}
                        onChange={(e) => setNoteText(e.target.value)}
                        placeholder="Record evidence review, counterparty checks, or escalation decision…"
                        required
                        value={noteText}
                      />
                    </label>
                  </div>
                  <button className="secondary-button" disabled={isAddingNote || !noteText.trim()} type="submit">
                    {isAddingNote ? 'Posting…' : 'Add Note'}
                  </button>
                </form>

                {activeDetail.notes.length ? (
                  <ul className="case-notes-timeline">
                    {activeDetail.notes.map((n) => (
                      <li key={n.id}>
                        <div className="case-note-meta">
                          <strong>{n.author}</strong>
                          <span>{new Date(n.createdAt).toLocaleString()}</span>
                        </div>
                        <p>{n.note}</p>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="state-description">No investigator notes recorded yet.</p>
                )}
              </div>
            </div>
          )}
        </Panel>
      </div>

      {activeDetail && (
        <div className="section-spacer">
          <Panel
            title={`Linked transaction evidence (${activeDetail.transactions.length})`}
            subtitle="Persisted ledger transactions and AI component scores tied to this investigation case"
          >
            <TransactionTable transactions={activeDetail.transactions} />
          </Panel>
        </div>
      )}

      <dialog aria-labelledby="new-case-dialog-title" className="modal-dialog" ref={dialogRef}>
        <div className="modal-dialog-header">
          <h2 id="new-case-dialog-title">Create Investigation Case</h2>
          <button
            aria-label="Close dialog"
            className="text-button"
            onClick={() => dialogRef.current?.close()}
            type="button"
          >
            Close
          </button>
        </div>
        <form className="modal-dialog-form" onSubmit={(e) => void createNewCase(e)}>
          <label htmlFor="new-case-title">
            Case title
            <input
              id="new-case-title"
              maxLength={200}
              onChange={(e) => setNewTitle(e.target.value)}
              placeholder="Enter investigation title"
              required
              value={newTitle}
            />
          </label>
          <div className="case-form-row">
            <label htmlFor="new-case-priority">
              Priority
              <select
                id="new-case-priority"
                onChange={(e) => setNewPriority(e.target.value as RiskCategory)}
                value={newPriority}
              >
                <option value="Investigation Alert">Investigation Alert</option>
                <option value="Review">Review</option>
                <option value="Monitor">Monitor</option>
              </select>
            </label>
            <label htmlFor="new-case-analysis">
              Link CSV network analysis (optional)
              <select
                id="new-case-analysis"
                onChange={(e) => setNewAnalysisId(e.target.value)}
                value={newAnalysisId}
              >
                <option value="">None (standalone / manual)</option>
                {analyses.map((a) => (
                  <option key={a.id} value={a.id}>
                    {a.fileName} ({a.id.slice(0, 8)}…)
                  </option>
                ))}
              </select>
            </label>
          </div>
          <label htmlFor="new-case-accounts">
            Involved account IDs (comma or space separated)
            <input
              id="new-case-accounts"
              onChange={(e) => setNewAccountsText(e.target.value)}
              placeholder="Comma-separated account IDs"
              value={newAccountsText}
            />
          </label>
          <label htmlFor="new-case-txs">
            Transaction IDs (optional, comma or space separated)
            <input
              id="new-case-txs"
              onChange={(e) => setNewTxIdsText(e.target.value)}
              placeholder="Comma-separated transaction IDs"
              value={newTxIdsText}
            />
          </label>
          <label htmlFor="new-case-summary">
            Case summary
            <textarea
              id="new-case-summary"
              onChange={(e) => setNewSummary(e.target.value)}
              placeholder="Describe the suspicious pattern or escalation reason…"
              rows={3}
              value={newSummary}
            />
          </label>
          <label htmlFor="new-case-note">
            Initial investigator note (optional)
            <input
              id="new-case-note"
              onChange={(e) => setNewInitialNote(e.target.value)}
              placeholder="Initial triage observation"
              value={newInitialNote}
            />
          </label>
          <div className="modal-dialog-actions">
            <button
              className="secondary-button"
              onClick={() => dialogRef.current?.close()}
              type="button"
            >
              Cancel
            </button>
            <button className="primary-button" disabled={isSubmittingNew} type="submit">
              {isSubmittingNew ? 'Creating…' : 'Create Case'}
            </button>
          </div>
        </form>
      </dialog>
    </>
  )
}
