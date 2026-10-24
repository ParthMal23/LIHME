import { useState, useRef, useEffect } from 'react'

interface TraceStep {
  step: number
  action: string
  detail?: string
  count?: number
  domains?: { id: number; label: string }[]
  candidates?: { id: number; label: string; distance: number; relevance?: number }[]
  selected?: { id: number; label: string; distance: number; relevance?: number }[]
  threshold?: number
  domain_id?: number
  domain_label?: string
  category_id?: number
  trace_id?: number
  episodes_in_subtree?: number
  hits?: TraceResult[]
  results?: TraceResult[]
}

interface TraceResult {
  id: number
  content: string
  importance: number
  distance: number
  score: number
  parent_id?: number
  path?: number[]
}

interface TraceData {
  query: string
  steps: TraceStep[]
  final_results: TraceResult[]
  route: string
}

interface TracePanelProps {
  onHighlight: (ids: Set<string>) => void
  onTreeRefresh: () => void
}

const ACTION_LABELS: Record<string, string> = {
  check_memories:   'CHECK_MEMORY_STORE',
  embed_query:      'EMBED_QUERY       ',
  scan_domains:     'SCAN_DOMAINS      ',
  select_domain:    'SELECT_DOMAIN     ',
  select_category:  'SELECT_CATEGORY   ',
  select_trace:     'SELECT_TRACE      ',
  retrieve_episodes:'RETRIEVE_EPISODES ',
  rank_results:     'RANK_RESULTS      ',
  flat_fallback:    'FLAT_FALLBACK     ',
  match_domains:    'MATCH_DOMAINS     ',
  search_subtree:   'SEARCH_SUBTREE    ',
  no_memories:      'NO_MEMORIES       ',
  wide_beam_retry:  'WIDE_BEAM_RETRY   ',
  keyword_fallback: 'KEYWORD_FALLBACK  ',
}

const ACTION_COLORS: Record<string, string> = {
  check_memories:    '#484f58',
  embed_query:       '#8b949e',
  scan_domains:      '#58a6ff',
  select_domain:     '#3fb950',
  select_category:   '#3fb950',
  select_trace:      '#3fb950',
  retrieve_episodes: '#56d364',
  match_domains:     '#58a6ff',
  search_subtree:    '#58a6ff',
  rank_results:      '#56d364',
  flat_fallback:     '#e3b341',
  no_memories:       '#f85149',
  wide_beam_retry:   '#e3b341',
  keyword_fallback:  '#e3b341',
}

function padStep(n: number): string {
  return String(n).padStart(2, '0')
}

export function TracePanel({ onHighlight, onTreeRefresh }: TracePanelProps) {
  const [query, setQuery] = useState('')
  const [traceData, setTraceData] = useState<TraceData | null>(null)
  const [loading, setLoading] = useState(false)
  const [currentStep, setCurrentStep] = useState(-1)
  const [playing, setPlaying] = useState(false)
  const timerRef = useRef<number | null>(null)
  const stepListRef = useRef<HTMLDivElement>(null)

  // Cleanup timer on unmount
  useEffect(() => {
    return () => {
      if (timerRef.current) clearTimeout(timerRef.current)
    }
  }, [])

  // Playback logic
  useEffect(() => {
    if (!playing || !traceData) return

    if (currentStep >= traceData.steps.length - 1) {
      setPlaying(false)
      return
    }

    timerRef.current = window.setTimeout(() => {
      setCurrentStep(prev => prev + 1)
    }, 1200)

    return () => {
      if (timerRef.current) clearTimeout(timerRef.current)
    }
  }, [playing, currentStep, traceData])

  // Auto-scroll to current step
  useEffect(() => {
    if (currentStep < 0 || !stepListRef.current) return
    const el = stepListRef.current.querySelector(`[data-step="${currentStep}"]`)
    if (el) el.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }, [currentStep])

  // Update highlights based on current step
  useEffect(() => {
    if (!traceData || currentStep < 0) {
      onHighlight(new Set())
      return
    }

    const step = traceData.steps[currentStep]
    const ids = new Set<string>()

    if (step.action === 'select_domain' && step.selected) {
      step.selected.forEach(d => ids.add(String(d.id)))
    }

    if (step.action === 'select_category' && step.selected) {
      if (step.domain_id) ids.add(String(step.domain_id))
      step.selected.forEach(c => ids.add(String(c.id)))
    }

    if (step.action === 'select_trace' && step.selected) {
      if (step.category_id) ids.add(String(step.category_id))
      step.selected.forEach(t => ids.add(String(t.id)))
    }

    if (step.action === 'retrieve_episodes' && step.hits) {
      if (step.trace_id) ids.add(String(step.trace_id))
      step.hits.forEach(h => {
        if (h.path) h.path.forEach(nodeId => ids.add(String(nodeId)))
        else ids.add(String(h.id))
      })
    }

    if (step.action === 'rank_results' && step.results) {
      step.results.forEach(r => {
        if (r.score > 0 && r.path) {
          r.path.forEach(nodeId => ids.add(String(nodeId)))
        }
      })
    }

    onHighlight(ids)
  }, [currentStep, traceData, onHighlight])

  const runTrace = async () => {
    if (!query.trim()) return
    setLoading(true)
    setTraceData(null)
    setCurrentStep(-1)
    setPlaying(false)

    try {
      const res = await fetch('/trace', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: query.trim() }),
      })
      const data: TraceData = await res.json()
      setTraceData(data)
      onTreeRefresh()
    } catch (err) {
      void err
    } finally {
      setLoading(false)
    }
  }

  const startPlayback = () => {
    if (!traceData) return
    if (currentStep < 0) {
      setCurrentStep(0)
    }
    setPlaying(true)
  }

  const resetPlayback = () => {
    setCurrentStep(-1)
    setPlaying(false)
    onHighlight(new Set())
  }

  const stepForward = () => {
    if (!traceData) return
    setPlaying(false)
    setCurrentStep(prev => Math.min(prev + 1, traceData.steps.length - 1))
  }

  const stepBackward = () => {
    setPlaying(false)
    setCurrentStep(prev => Math.max(prev - 1, 0))
  }

  const totalSteps = traceData?.steps.length ?? 0
  const displayStep = currentStep >= 0 ? currentStep + 1 : 0

  return (
    <div style={{
      display: 'flex',
      flexDirection: 'column',
      height: '100%',
      background: 'var(--surface)',
      fontFamily: 'var(--font)',
    }}>
      {/* Header row */}
      <div style={{
        display: 'flex',
        alignItems: 'center',
        gap: 12,
        padding: '6px 12px',
        borderBottom: '1px solid var(--border-dim)',
        flexShrink: 0,
      }}>
        <span style={{
          fontSize: 9,
          fontWeight: 700,
          letterSpacing: '0.12em',
          color: 'var(--dim)',
          textTransform: 'uppercase',
        }}>
          RETRIEVAL TRACE
        </span>

        {/* Query input */}
        <div style={{ flex: 1, display: 'flex', alignItems: 'center', gap: 6 }}>
          <span style={{ color: 'var(--green)', fontSize: 11, fontWeight: 700 }}>&gt;</span>
          <input
            type="text"
            value={query}
            onChange={e => setQuery(e.target.value)}
            onKeyDown={e => e.key === 'Enter' && runTrace()}
            placeholder="enter a query..."
            style={{
              flex: 1,
              background: 'transparent',
              border: 'none',
              outline: 'none',
              fontFamily: 'var(--font)',
              fontSize: 11,
              color: 'var(--green-hi)',
              caretColor: 'var(--green)',
            }}
          />
          <button
            onClick={runTrace}
            disabled={loading || !query.trim()}
            style={{
              background: 'transparent',
              border: '1px solid var(--green)',
              color: 'var(--green)',
              fontFamily: 'var(--font)',
              fontSize: 9,
              fontWeight: 700,
              letterSpacing: '0.1em',
              padding: '2px 8px',
              borderRadius: 2,
              cursor: loading || !query.trim() ? 'not-allowed' : 'pointer',
              opacity: loading || !query.trim() ? 0.4 : 1,
              transition: 'all 0.2s ease',
            }}
          >
            {loading ? '...' : 'RUN'}
          </button>
        </div>

        {/* Playback controls */}
        {traceData && (
          <div style={{ display: 'flex', alignItems: 'center', gap: 4, flexShrink: 0 }}>
            <CtrlBtn onClick={stepBackward} disabled={currentStep <= 0}>[&#9664;]</CtrlBtn>
            <CtrlBtn
              onClick={playing ? () => setPlaying(false) : startPlayback}
              highlight
            >
              {playing ? '[&#9646;&#9646; PAUSE]' : '[&#9654;&#9654; PLAY]'}
            </CtrlBtn>
            <CtrlBtn onClick={stepForward} disabled={!traceData || currentStep >= totalSteps - 1}>[&#9654;]</CtrlBtn>
            <CtrlBtn onClick={resetPlayback}>[&#10005; RESET]</CtrlBtn>
            <span style={{
              fontSize: 9,
              color: 'var(--dim)',
              letterSpacing: '0.04em',
              padding: '0 4px',
            }}>
              [{padStep(displayStep)}/{padStep(totalSteps)}]
            </span>
          </div>
        )}
      </div>

      {/* Step list */}
      <div
        ref={stepListRef}
        style={{
          flex: 1,
          overflowY: 'auto',
          padding: '6px 0',
        }}
      >
        {!traceData && !loading && (
          <div style={{
            padding: '20px 16px',
            color: 'var(--dim)',
            fontSize: 10,
          }}>
            <span>&gt; enter a query to trace retrieval</span>
            <span style={{ animation: 'blink 1s step-end infinite', display: 'inline-block' }}>_</span>
          </div>
        )}

        {traceData && (
          <>
            {/* Route info */}
            <div style={{
              padding: '4px 12px 6px',
              fontSize: 9,
              letterSpacing: '0.06em',
              color: 'rgba(227,179,65,0.6)',
              borderBottom: '1px solid var(--border-dim)',
              marginBottom: 4,
            }}>
              ROUTE: <span style={{ color: 'var(--amber)' }}>{traceData.route}</span>
            </div>

            {/* Steps */}
            {traceData.steps.map((step, i) => {
              const isCurrent = i === currentStep
              const isPast = i < currentStep
              const color = ACTION_COLORS[step.action] ?? '#8b949e'
              const label = ACTION_LABELS[step.action] ?? step.action.toUpperCase().padEnd(18)

              let rowOpacity = 1
              if (currentStep >= 0) {
                if (isCurrent) rowOpacity = 1
                else if (isPast) rowOpacity = 0.5
                else rowOpacity = 0.3
              }

              return (
                <div
                  key={step.step}
                  data-step={i}
                  onClick={() => { setPlaying(false); setCurrentStep(i) }}
                  style={{
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 3,
                    padding: '4px 12px',
                    cursor: 'pointer',
                    opacity: rowOpacity,
                    borderLeft: isCurrent ? `2px solid ${color}` : '2px solid transparent',
                    background: isCurrent ? 'rgba(63,185,80,0.05)' : 'transparent',
                    transition: 'all 0.2s ease',
                  }}
                >
                  {/* Main line */}
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <span style={{
                      fontSize: 9,
                      fontWeight: 700,
                      color: isCurrent ? color : 'var(--dim)',
                      background: isCurrent ? `${color}20` : 'transparent',
                      border: `1px solid ${isCurrent ? color : 'var(--border-dim)'}`,
                      padding: '1px 4px',
                      borderRadius: 2,
                      letterSpacing: '0.04em',
                      minWidth: 28,
                      textAlign: 'center',
                      flexShrink: 0,
                    }}>
                      {padStep(step.step)}
                    </span>
                    <span style={{
                      fontSize: 10,
                      fontWeight: 600,
                      color: isCurrent ? color : 'var(--muted)',
                      letterSpacing: '0.04em',
                      fontVariantNumeric: 'tabular-nums',
                    }}>
                      {label}
                    </span>
                    {step.detail && (
                      <span style={{ fontSize: 9, color: 'var(--dim)', marginLeft: 4 }}>
                        {step.detail}
                      </span>
                    )}
                  </div>

                  {/* Candidates for select_domain / match_domains */}
                  {(step.action === 'select_domain' || step.action === 'match_domains') &&
                    step.candidates && isCurrent && (
                    <div style={{ paddingLeft: 36, display: 'flex', flexDirection: 'column', gap: 1 }}>
                      {step.candidates.map(c => {
                        const isSelected = step.selected?.some(s => s.id === c.id)
                        return (
                          <div key={c.id} style={{
                            fontSize: 9,
                            color: isSelected ? 'var(--green)' : 'var(--dim)',
                            display: 'flex',
                            alignItems: 'center',
                            gap: 4,
                          }}>
                            <span>{isSelected ? '\u2192' : '\u2717'}</span>
                            <span>{c.label}</span>
                            <span style={{ color: 'var(--border)' }}>(dist: {c.distance})</span>
                          </div>
                        )
                      })}
                    </div>
                  )}

                  {/* Search subtree hits */}
                  {step.action === 'search_subtree' && step.hits && isCurrent && (
                    <div style={{ paddingLeft: 36, display: 'flex', flexDirection: 'column', gap: 1 }}>
                      <div style={{ fontSize: 9, color: 'var(--cyan)' }}>
                        domain: {step.domain_label} ({step.episodes_in_subtree} eps)
                      </div>
                      {step.hits.map(h => (
                        <div key={h.id} style={{
                          fontSize: 9,
                          color: 'var(--muted)',
                          overflow: 'hidden',
                          textOverflow: 'ellipsis',
                          whiteSpace: 'nowrap',
                          maxWidth: 320,
                        }}>
                          {h.content} <span style={{ color: 'var(--dim)' }}>(score: {h.score})</span>
                        </div>
                      ))}
                    </div>
                  )}

                  {/* Rank results */}
                  {step.action === 'rank_results' && step.results && isCurrent && (
                    <div style={{ paddingLeft: 36, display: 'flex', flexDirection: 'column', gap: 1 }}>
                      {step.results.map((r, j) => (
                        <div key={r.id} style={{
                          fontSize: 9,
                          color: 'var(--green)',
                          overflow: 'hidden',
                          textOverflow: 'ellipsis',
                          whiteSpace: 'nowrap',
                          maxWidth: 320,
                        }}>
                          {j + 1}. {r.content}{' '}
                          <span style={{ color: 'var(--dim)' }}>(score: {r.score})</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )
            })}
          </>
        )}
      </div>
    </div>
  )
}

/* ─── Small helper component ─────────────────────────────────────────────── */
interface CtrlBtnProps {
  onClick: () => void
  disabled?: boolean
  highlight?: boolean
  children: React.ReactNode
}

function CtrlBtn({ onClick, disabled = false, highlight = false, children }: CtrlBtnProps) {
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      style={{
        background: 'transparent',
        border: 'none',
        fontFamily: 'var(--font)',
        fontSize: 9,
        fontWeight: 600,
        letterSpacing: '0.06em',
        color: disabled
          ? 'var(--border)'
          : highlight
            ? 'var(--green)'
            : 'var(--muted)',
        cursor: disabled ? 'not-allowed' : 'pointer',
        padding: '2px 4px',
        transition: 'color 0.15s ease',
      }}
      // eslint-disable-next-line react/no-danger
      dangerouslySetInnerHTML={{ __html: String(children) }}
    />
  )
}
