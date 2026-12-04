import { useState, type FormEvent } from 'react'
import { Navigate, useNavigate } from 'react-router-dom'
import { LockKeyhole, ShieldCheck } from 'lucide-react'

type AuthMode = 'login' | 'signup'

type AuthUser = {
  name: string
  email: string
  passwordHash: string
}

const usersKey = 'muletrace-demo-users'
const sessionKey = 'muletrace-demo-session'

async function passwordHash(password: string) {
  const bytes = new TextEncoder().encode(password)
  const digest = await crypto.subtle.digest('SHA-256', bytes)
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, '0')).join('')
}

function readUsers(): AuthUser[] {
  try {
    return JSON.parse(localStorage.getItem(usersKey) ?? '[]') as AuthUser[]
  } catch {
    return []
  }
}

export function AuthPage({ mode }: { mode: AuthMode }) {
  const navigate = useNavigate()
  const [name, setName] = useState('')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [submitting, setSubmitting] = useState(false)

  if (mode === 'login' && localStorage.getItem(sessionKey)) {
    return <Navigate replace to="/" />
  }

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    setError('')
    setSubmitting(true)

    const normalizedEmail = email.trim().toLowerCase()
    try {
      if (mode === 'signup') {
        if (!name.trim()) throw new Error('Enter your full name.')
        if (password.length < 8) throw new Error('Password must be at least 8 characters.')

        const users = readUsers()
        if (users.some((user) => user.email === normalizedEmail)) {
          throw new Error('An account already exists for this email.')
        }

        const user: AuthUser = {
          name: name.trim(),
          email: normalizedEmail,
          passwordHash: await passwordHash(password),
        }
        localStorage.setItem(usersKey, JSON.stringify([...users, user]))
        localStorage.setItem(sessionKey, JSON.stringify({ name: user.name, email: user.email }))
        navigate('/', { replace: true })
        return
      }

      const user = readUsers().find((candidate) => candidate.email === normalizedEmail)
      if (!user || user.passwordHash !== await passwordHash(password)) {
        throw new Error('The email or password is incorrect.')
      }

      localStorage.setItem(sessionKey, JSON.stringify({ name: user.name, email: user.email }))
      navigate('/', { replace: true })
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Authentication could not be completed.')
    } finally {
      setSubmitting(false)
    }
  }

  const isSignup = mode === 'signup'

  return (
    <main className="auth-shell">
      <section className="auth-identity" aria-label="MuleTrace financial intelligence">
        <div className="auth-brand">
          <span className="auth-brand-mark"><ShieldCheck size={22} strokeWidth={1.7} /></span>
          <div>
            <strong>FINCRIME MONITOR</strong>
            <span>Financial intelligence</span>
          </div>
        </div>
        <div className="auth-identity-copy">
          <p>Financial Crime Operations</p>
          <h1>Secure intelligence for complex financial investigations.</h1>
          <div className="auth-control-lines" aria-hidden="true">
            <span /><span /><span />
          </div>
        </div>
        <div className="auth-system">
          <span className="auth-status-dot" />
          <span>Investigation environment</span>
          <strong>Protected access</strong>
        </div>
      </section>

      <section className="auth-form-panel">
        <div className="auth-form-wrap">
          <div className="auth-form-heading">
            <span className="auth-lock"><LockKeyhole size={18} /></span>
            <p>{isSignup ? 'New investigator account' : 'Secure investigator access'}</p>
            <h2>{isSignup ? 'Create account' : 'Sign in'}</h2>
          </div>

          <form className="auth-form" onSubmit={submit}>
            {isSignup && (
              <label>
                Full name
                <input
                  autoComplete="name"
                  onChange={(event) => setName(event.target.value)}
                  placeholder="Alex Kim"
                  required
                  value={name}
                />
              </label>
            )}
            <label>
              Work email
              <input
                autoComplete="email"
                inputMode="email"
                onChange={(event) => setEmail(event.target.value)}
                placeholder="analyst@institution.gov"
                required
                type="email"
                value={email}
              />
            </label>
            <label>
              Password
              <input
                autoComplete={isSignup ? 'new-password' : 'current-password'}
                minLength={isSignup ? 8 : 1}
                onChange={(event) => setPassword(event.target.value)}
                placeholder={isSignup ? 'Minimum 8 characters' : 'Enter your password'}
                required
                type="password"
                value={password}
              />
            </label>

            {!isSignup && (
              <div className="auth-form-options">
                <label className="auth-checkbox">
                  <input type="checkbox" />
                  <span>Remember this device</span>
                </label>
                <button type="button" className="auth-link-button">Forgot password?</button>
              </div>
            )}

            {error && <p className="auth-error" role="alert">{error}</p>}

            <button className="auth-submit" disabled={submitting} type="submit">
              {submitting ? 'Please wait...' : isSignup ? 'Create account' : 'Sign in'}
            </button>
          </form>

          <p className="auth-switch">
            {isSignup ? 'Already have an account?' : 'New to the investigation workspace?'}
            {' '}
            <button type="button" onClick={() => navigate(isSignup ? '/login' : '/signup')}>
              {isSignup ? 'Sign in' : 'Create account'}
            </button>
          </p>
        </div>
        <p className="auth-footer">Authorized personnel only · Activity may be monitored</p>
      </section>
    </main>
  )
}
