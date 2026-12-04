import { useEffect, useRef, useState, type FormEvent } from 'react'
import { PageHeader } from '../components/PageHeader'
import { Panel } from '../components/Panel'
import { StateNotice } from '../components/StateNotice'
import { TransactionTable } from '../components/TransactionTable'
import { apiRequest } from '../lib/apiClient'
import type { Transaction } from '../types/api'

type TransactionResponse = {
  transaction: Transaction
  warnings: string[]
}

export function TransactionsPage() {
  const [transactions, setTransactions] = useState<Transaction[]>([])
  const [loadError, setLoadError] = useState<string | null>(null)
  const [refreshKey, setRefreshKey] = useState(0)
  const [submitError, setSubmitError] = useState<string | null>(null)
  const [message, setMessage] = useState<string | null>(null)
  const [isSubmitting, setIsSubmitting] = useState(false)
  const [simulationActive, setSimulationActive] = useState(false)
  const [simulationSending, setSimulationSending] = useState(false)
  const [simulationCount, setSimulationCount] = useState(0)
  const [simulationError, setSimulationError] = useState<string | null>(null)
  const [lastUpdated, setLastUpdated] = useState<Date | null>(null)
  const simulationSequence = useRef(0)
  const [senderAccountId, setSenderAccountId] = useState('')
  const [receiverAccountId, setReceiverAccountId] = useState('')
  const [amount, setAmount] = useState('')
  const [currency, setCurrency] = useState('USD')
  const [channel, setChannel] = useState('online')

  useEffect(() => {
    let active = true
    const refresh = async () => {
      try {
        const result = await apiRequest<{ transactions: Transaction[] }>('/transactions?limit=100')
        if (active) {
          setTransactions(result.transactions)
          setLoadError(null)
          setLastUpdated(new Date())
        }
      } catch (cause) {
        if (active) setLoadError(cause instanceof Error ? cause.message : 'Could not load transactions.')
      }
    }
    void refresh()
    const interval = window.setInterval(() => void refresh(), 5000)
    return () => {
      active = false
      window.clearInterval(interval)
    }
  }, [refreshKey])

  useEffect(() => {
    if (!simulationActive) return

    let active = true
    let timer = 0
    const maxEvents = 10
    const sendNextTransaction = async () => {
      if (!active) return
      if (simulationSequence.current >= maxEvents) {
        setSimulationActive(false)
        return
      }

      const sequence = simulationSequence.current + 1
      const senderIndex = (sequence - 1) % 7
      const receiverIndex = (sequence * 3) % 7
      const amounts = [125, 480, 1250, 3800, 9200]
      const channels = ['online', 'mobile', 'wire', 'online', 'mobile']
      setSimulationSending(true)
      try {
        const result = await apiRequest<TransactionResponse>('/transactions', {
          method: 'POST',
          body: JSON.stringify({
            id: `SIM-${crypto.randomUUID()}`,
            senderAccountId: `SIM-ACC-${String(100 + senderIndex).padStart(3, '0')}`,
            receiverAccountId: `SIM-ACC-${String(200 + receiverIndex).padStart(3, '0')}`,
            amount: amounts[(sequence - 1) % amounts.length],
            currency: 'USD',
            timestamp: new Date().toISOString(),
            channel: channels[(sequence - 1) % channels.length]
          })
        })
        if (!active) return
        setSimulationSending(false)
        simulationSequence.current = sequence
        setSimulationCount(sequence)
        setRefreshKey((key) => key + 1)
        if (result.warnings.length) {
          setSimulationError(`Transaction saved, but model scoring reported: ${result.warnings.join(' ')}`)
          setSimulationActive(false)
          return
        }
        if (sequence >= maxEvents) {
          setSimulationActive(false)
          return
        }
        timer = window.setTimeout(() => void sendNextTransaction(), 6000)
      } catch (cause) {
        if (!active) return
        setSimulationSending(false)
        setSimulationError(cause instanceof Error ? cause.message : 'The demo feed stopped unexpectedly.')
        setSimulationActive(false)
      }
    }

    timer = window.setTimeout(() => void sendNextTransaction(), 500)
    return () => {
      active = false
      window.clearTimeout(timer)
    }
  }, [simulationActive])

  const submitTransaction = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    setIsSubmitting(true)
    setSubmitError(null)
    setMessage(null)
    try {
      const result = await apiRequest<TransactionResponse>('/transactions', {
        method: 'POST',
        body: JSON.stringify({
          senderAccountId,
          receiverAccountId,
          amount: Number(amount),
          currency,
          channel
        })
      })
      const riskAssessment = result.transaction.riskAssessment
      setMessage(
        riskAssessment?.finalScore == null
          ? `Transaction ${result.transaction.id} saved, but no model score was available.`
          : `Transaction ${result.transaction.id} scored ${riskAssessment.finalScore.toFixed(1)} (${riskAssessment.category}).`
      )
      if (result.warnings.length) setSubmitError(`Model warning: ${result.warnings.join(' ')}`)
      setSenderAccountId('')
      setReceiverAccountId('')
      setAmount('')
      setRefreshKey((key) => key + 1)
    } catch (cause) {
      setSubmitError(cause instanceof Error ? cause.message : 'Transaction could not be submitted.')
    } finally {
      setIsSubmitting(false)
    }
  }

  const startSimulation = () => {
    simulationSequence.current = 0
    setSimulationCount(0)
    setSimulationSending(false)
    setSimulationError(null)
    setSimulationActive(true)
  }

  return (
    <>
      <PageHeader
        title="Live Transactions"
        description="Submit a transaction to store it, score it with the AI models, and refresh the dashboard."
      />

      {submitError && <StateNotice title="Transaction processing needs attention" description={submitError} variant="error" />}
      {message && !submitError && <StateNotice title="Transaction processed" description={message} />}
      {loadError && <StateNotice title="Transactions could not be loaded" description={loadError} variant="error" />}
      {simulationError && <StateNotice title="Demo feed needs attention" description={simulationError} variant="error" />}

      <Panel title="Simulated live feed" subtitle="Generate up to 10 sample transactions and send each through validation, risk scoring, and database storage.">
        <div className="simulator-control">
          <div className="simulator-status">
            <span aria-hidden="true" className={`service-dot ${simulationActive ? 'is-online simulator-pulse' : ''}`} />
            <div>
              <strong>{simulationActive ? 'Feed running' : 'Feed stopped'}</strong>
              <span>{simulationCount} of 10 sample transactions processed</span>
            </div>
          </div>
          {simulationActive
            ? <button className="secondary-button" disabled={simulationSending} onClick={() => setSimulationActive(false)} type="button">{simulationSending ? 'Scoring current transaction…' : 'Stop feed'}</button>
            : <button className="primary-button" disabled={isSubmitting} onClick={startSimulation} type="button">Start demo feed</button>}
        </div>
      </Panel>

      <div className="section-spacer">
      <Panel title="Submit a transaction manually" subtitle="Amounts are capped at 10,000,000 per the AI service contract">
        <form className="transaction-form" onSubmit={submitTransaction}>
          <label>
            Sender account
            <input autoComplete="off" maxLength={120} onChange={(event) => setSenderAccountId(event.target.value)} required value={senderAccountId} />
          </label>
          <label>
            Receiver account
            <input autoComplete="off" maxLength={120} onChange={(event) => setReceiverAccountId(event.target.value)} required value={receiverAccountId} />
          </label>
          <label>
            Amount
            <input max="10000000" min="0.01" onChange={(event) => setAmount(event.target.value)} required step="0.01" type="number" value={amount} />
          </label>
          <label>
            Currency
            <input maxLength={3} minLength={3} onChange={(event) => setCurrency(event.target.value.toUpperCase())} pattern="[A-Za-z]{3}" required title="Enter a three-letter currency code" value={currency} />
          </label>
          <label>
            Channel
            <select onChange={(event) => setChannel(event.target.value)} value={channel}>
              <option value="online">Online</option>
              <option value="mobile">Mobile</option>
              <option value="wire">Wire</option>
              <option value="atm">ATM</option>
              <option value="pos">Point of sale</option>
            </select>
          </label>
          <button className="primary-button" disabled={isSubmitting || simulationActive} type="submit">
            {isSubmitting ? 'Scoring transaction…' : 'Submit and score'}
          </button>
        </form>
      </Panel>
      </div>

      <div className="section-spacer">
        <Panel title="Transaction history" subtitle={`Automatically refreshed every 5 seconds${lastUpdated ? ` · Last updated ${lastUpdated.toLocaleTimeString()}` : ''}`}>
          {loadError
            ? <div className="panel-body"><p className="state-description">Connect PostgreSQL and the backend to view saved transactions.</p></div>
            : <TransactionTable transactions={transactions} />}
        </Panel>
      </div>
    </>
  )
}
