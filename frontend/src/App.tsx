import { Route, Routes } from 'react-router-dom'
import { AppShell } from './components/AppShell'
import { AnalyticsPage } from './pages/AnalyticsPage'
import { CasesPage } from './pages/CasesPage'
import { DashboardPage } from './pages/DashboardPage'
import { NetworkExplorerPage } from './pages/NetworkExplorerPage'
import { PendingPage } from './pages/PendingPage'
import { TransactionsPage } from './pages/TransactionsPage'

function App() {
  return (
    <AppShell>
      <Routes>
        <Route path="/" element={<DashboardPage />} />
        <Route
          path="/transactions"
          element={<TransactionsPage />}
        />
        <Route
          path="/network"
          element={<NetworkExplorerPage />}
        />
        <Route
          path="/cases"
          element={<CasesPage />}
        />
        <Route
          path="/analytics"
          element={<AnalyticsPage />}
        />
        <Route path="*" element={<PendingPage title="Page not found" description="This page is not available." />} />
      </Routes>
    </AppShell>
  )
}

export default App
