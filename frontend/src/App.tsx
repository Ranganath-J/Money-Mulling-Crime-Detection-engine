import { Navigate, Route, Routes, useLocation } from 'react-router-dom'
import type { ReactNode } from 'react'
import { AppShell } from './components/AppShell'
import { AnalyticsPage } from './pages/AnalyticsPage'
import { CasesPage } from './pages/CasesPage'
import { DashboardPage } from './pages/DashboardPage'
import { NetworkExplorerPage } from './pages/NetworkExplorerPage'
import { PendingPage } from './pages/PendingPage'
import { TransactionsPage } from './pages/TransactionsPage'
import { AuthPage } from './pages/AuthPage'

const sessionKey = 'muletrace-demo-session'

function ProtectedRoute({ children }: { children: ReactNode }) {
  const location = useLocation()
  const session = localStorage.getItem(sessionKey)
  if (!session) {
    return <Navigate replace state={{ from: location.pathname }} to="/login" />
  }
  return children
}

function App() {
  return (
    <Routes>
      <Route path="/login" element={<AuthPage mode="login" />} />
      <Route path="/signup" element={<AuthPage mode="signup" />} />
      <Route
        path="/*"
        element={
          <ProtectedRoute>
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
          </ProtectedRoute>
        }
      />
    </Routes>
  )
}

export default App
