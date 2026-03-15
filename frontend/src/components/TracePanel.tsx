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
  check_memories: 'Check Memory Store',
  embed_query: 'Generate Embedding',
  scan_domains: 'Scan Domain Nodes',
  select_domain: 'Route to Domain',
  select_category: 'Route to Category',
  select_trace: 'Route to Trace',
  retrieve_episodes: 'Retrieve Episodes',
  rank_results: 'Rank by Score',
  flat_fallback: 'Flat Fallback Search',
  match_domains: 'Match Best Domains',
  search_subtree: 'Search Subtree',
  no_memories: 'No Memories',
  wide_beam_retry: 'Wide Beam Retry',
  keyword_fallback: 'Keyword Fallback',
}

const ACTION_COLORS: Record<string, string> = {
  check_memories: '#6366f1',
  embed_query: '#8b5cf6',
  scan_domains: '#6366f1',
  select_domain: '#a78bfa',
  select_category: '#c084fc',
  select_trace: '#38bdf8',
  retrieve_episodes: '#22d3ee',
  match_domains: '#a78bfa',
  search_subtree: '#38bdf8',
  rank_results: '#22c55e',
  flat_fallback: '#f59e0b',
  no_memories: '#ef4444',
  wide_beam_retry: '#f59e0b',
  keyword_fallback: '#fb923c',
}

export function TracePanel({ onHighlight, onTreeRefresh }: TracePanelProps) {
  const [query, setQuery] = useState('')
  const [traceData, setTraceData] = useState<TraceData | null>(null)
  const [loading, setLoading] = useState(false)
  const [currentStep, setCurrentStep] = useState(-1)
  const [playing, setPlaying] = useState(false)
  const timerRef = useRef<number | null>(null)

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

  // Update highlights based on current step — only show the actual traversal path
  useEffect(() => {
    if (!traceData || currentStep < 0) {
      onHighlight(new Set())
      return
    }

    const step = traceData.steps[currentStep]
    const ids = new Set<string>()

    // Progressive highlighting — each level lights up the selected node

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
      console.error('Trace failed:', err)
    } finally {
      setLoading(false)
    }
  }

  const startPlayback = () => {
    if (!traceData) return
    setCurrentStep(0)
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

  return (
    <div className="w-80 border-l border-zinc-800 bg-zinc-950 flex flex-col">
      {/* Header */}
      <div className="p-4 border-b border-zinc-800">
        <h3 className="text-sm font-semibold text-zinc-200 mb-3">Retrieval Trace</h3>
        <div className="flex gap-2">
          <input
            type="text"
            value={query}
            onChange={e => setQuery(e.target.value)}
            onKeyDown={e => e.key === 'Enter' && runTrace()}
            placeholder="Enter a query..."
            className="flex-1 bg-zinc-900 border border-zinc-700 rounded-lg px-3 py-2 text-xs text-zinc-100 placeholder-zinc-500 focus:outline-none focus:border-indigo-500"
          />
          <button
            onClick={runTrace}
            disabled={loading || !query.trim()}
            className="bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-white px-3 py-2 rounded-lg text-xs font-medium transition-colors"
          >
            {loading ? '...' : 'Trace'}
          </button>
        </div>
      </div>

      {/* Playback controls */}
      {traceData && (
        <div className="px-4 py-2 border-b border-zinc-800 flex items-center gap-2">
          <button
            onClick={stepBackward}
            disabled={currentStep <= 0}
            className="text-zinc-400 hover:text-zinc-100 disabled:opacity-30 text-xs px-2 py-1"
          >
            Prev
          </button>
          <button
            onClick={playing ? () => setPlaying(false) : startPlayback}
            className="bg-amber-600 hover:bg-amber-500 text-white text-xs px-3 py-1 rounded font-medium"
          >
            {playing ? 'Pause' : currentStep >= 0 ? 'Resume' : 'Play'}
          </button>
          <button
            onClick={stepForward}
            disabled={!traceData || currentStep >= traceData.steps.length - 1}
            className="text-zinc-400 hover:text-zinc-100 disabled:opacity-30 text-xs px-2 py-1"
          >
            Next
          </button>
          <button
            onClick={resetPlayback}
            className="text-zinc-500 hover:text-zinc-300 text-xs px-2 py-1 ml-auto"
          >
            Reset
          </button>
          <span className="text-[10px] text-zinc-600">
            {currentStep >= 0 ? currentStep + 1 : 0}/{traceData.steps.length}
          </span>
        </div>
      )}

      {/* Steps */}
      <div className="flex-1 overflow-y-auto p-4 space-y-2">
        {traceData && (
          <>
            <div className="text-[10px] text-zinc-600 mb-2">
              Route: <span className="text-zinc-400 font-medium">{traceData.route}</span>
            </div>
            {traceData.steps.map((step, i) => (
              <div
                key={step.step}
                className={`
                  rounded-lg border p-3 text-xs transition-all duration-300 cursor-pointer
                  ${i === currentStep
                    ? 'border-amber-500 bg-amber-500/10'
                    : i < currentStep
                      ? 'border-zinc-700 bg-zinc-900/50 opacity-60'
                      : 'border-zinc-800 bg-zinc-900/30 opacity-40'
                  }
                `}
                onClick={() => {
                  setPlaying(false)
                  setCurrentStep(i)
                }}
              >
                <div className="flex items-center gap-2 mb-1">
                  <span
                    className="w-5 h-5 rounded-full flex items-center justify-center text-[10px] font-bold text-white"
                    style={{ background: ACTION_COLORS[step.action] || '#666' }}
                  >
                    {step.step}
                  </span>
                  <span className="text-zinc-300 font-medium">
                    {ACTION_LABELS[step.action] || step.action}
                  </span>
                </div>

                {step.detail && (
                  <p className="text-zinc-500 text-[11px] ml-7">{step.detail}</p>
                )}

                {(step.action === 'select_domain' || step.action === 'match_domains') && step.candidates && (
                  <div className="ml-7 mt-1 space-y-0.5">
                    {step.candidates.map(c => {
                      const isSelected = step.selected?.some(s => s.id === c.id)
                      return (
                        <div
                          key={c.id}
                          className={`text-[10px] ${
                            isSelected ? 'text-green-400 font-medium' : 'text-zinc-600 line-through'
                          }`}
                        >
                          {isSelected ? '-> ' : '   '}
                          {c.label} (dist: {c.distance})
                          {!isSelected && ' [rejected]'}
                        </div>
                      )
                    })}
                  </div>
                )}

                {step.action === 'search_subtree' && step.hits && (
                  <div className="ml-7 mt-1 space-y-0.5">
                    <div className="text-[10px] text-indigo-400">
                      Domain: {step.domain_label} ({step.episodes_in_subtree} episodes)
                    </div>
                    {step.hits.map(h => (
                      <div key={h.id} className="text-[10px] text-zinc-400 truncate">
                        {h.content} (score: {h.score})
                      </div>
                    ))}
                  </div>
                )}

                {step.action === 'rank_results' && step.results && (
                  <div className="ml-7 mt-1 space-y-0.5">
                    {step.results.map((r, j) => (
                      <div key={r.id} className="text-[10px] text-emerald-400 truncate">
                        {j + 1}. {r.content} (score: {r.score})
                      </div>
                    ))}
                  </div>
                )}
              </div>
            ))}
          </>
        )}

        {!traceData && !loading && (
          <div className="text-zinc-600 text-xs text-center mt-8">
            Enter a query to trace how retrieval navigates the memory tree step by step.
          </div>
        )}
      </div>
    </div>
  )
}
