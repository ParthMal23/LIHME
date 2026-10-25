import { useState, useRef, useEffect } from 'react'
import { TreeView } from './components/TreeView'

interface Message {
  role: 'user' | 'assistant'
  content: string
  memoriesUsed?: number
  ts?: string
}

interface Command {
  name: string
  description: string
  glyph: string
  action: 'send' | 'clear' | 'help' | 'reset' | 'search'
}

const COMMANDS: Command[] = [
  { name: '/remember', description: 'store a fact into memory',      glyph: '◈', action: 'search' },
  { name: '/update',   description: 'update an existing memory',     glyph: '↺', action: 'search' },
  { name: '/delete',   description: 'delete a matching memory',      glyph: '⌫', action: 'search' },
  { name: '/recall',   description: 'search and return memories',    glyph: '⌕', action: 'search' },
  { name: '/clear',    description: 'wipe chat history',             glyph: '✕', action: 'clear'  },
  { name: '/reset',    description: 'start a new session',           glyph: '⏻', action: 'reset'  },
  { name: '/help',     description: 'show available commands',       glyph: '?', action: 'help'   },
]

function generateSessionId() {
  return `session-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
}

function ThinkingMsg() {
  return (
    <div className="msg-ai">
      <div className="msg-meta">
        <span className="msg-tag" style={{ color: 'var(--cyan)', border: '1px solid rgba(88,166,255,0.3)' }}>
          [LIHME]
        </span>
      </div>
      <div className="msg-content">
        <span className="thinking">processing</span>
      </div>
    </div>
  )
}

function App() {
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [memoryCount, setMemoryCount] = useState(0)
  const [treeRefreshKey, setTreeRefreshKey] = useState(0)
  const [sessionId, setSessionId] = useState(generateSessionId)
  const [cmdIndex, setCmdIndex] = useState(0)
  const messagesEndRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)

  // Derived: show palette when input starts with /
  const cmdFilter = input.startsWith('/')
    ? input.slice(1).toLowerCase()
    : null
  const filteredCmds = cmdFilter !== null
    ? COMMANDS.filter(c => c.name.slice(1).startsWith(cmdFilter))
    : []
  const showPalette = cmdFilter !== null && filteredCmds.length > 0

  // Reset selection when filter changes
  useEffect(() => {
    setCmdIndex(0)
  }, [cmdFilter])

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  const applyCommand = (cmd: Command) => {
    if (cmd.action === 'clear') {
      setMessages([])
      setInput('')
      return
    }
    if (cmd.action === 'reset') {
      setMessages([])
      setSessionId(generateSessionId())
      setMemoryCount(0)
      setTreeRefreshKey(prev => prev + 1)
      setInput('')
      return
    }
    if (cmd.action === 'help') {
      const helpText = COMMANDS.map(c => `  ${c.name.padEnd(10)} — ${c.description}`).join('\n')
      const ts = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
      setMessages(prev => [...prev, {
        role: 'assistant',
        content: `Available commands:\n${helpText}`,
        ts,
      }])
      setInput('')
      return
    }
    if (cmd.action === 'search') {
      setInput(cmd.name + ' ')
      inputRef.current?.focus()
      return
    }
    // 'send' — pass command as message
    setInput(cmd.name)
    inputRef.current?.focus()
  }

  const sendMessage = async () => {
    const trimmed = input.trim()
    if (!trimmed || loading) return

    // Handle slash commands that map to local actions
    const matchedCmd = COMMANDS.find(c => trimmed === c.name && c.action !== 'send')
    if (matchedCmd) {
      applyCommand(matchedCmd)
      return
    }

    const ts = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
    const userMsg: Message = { role: 'user', content: trimmed, ts }
    setMessages(prev => [...prev, userMsg])
    setInput('')
    setLoading(true)

    try {
      const res = await fetch('/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: trimmed, session_id: sessionId }),
      })
      const data = await res.json()
      const aiTs = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
      const assistantMsg: Message = {
        role: 'assistant',
        content: data.reply,
        memoriesUsed: data.memories_used,
        ts: aiTs,
      }
      setMessages(prev => [...prev, assistantMsg])
      setMemoryCount(data.memories_used)
      setTreeRefreshKey(prev => prev + 1)
    } catch {
      const errTs = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
      setMessages(prev => [
        ...prev,
        { role: 'assistant', content: 'Error: Could not reach the server.', ts: errTs },
      ])
    } finally {
      setLoading(false)
    }
  }

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (showPalette) {
      if (e.key === 'ArrowDown') {
        e.preventDefault()
        setCmdIndex(i => (i + 1) % filteredCmds.length)
        return
      }
      if (e.key === 'ArrowUp') {
        e.preventDefault()
        setCmdIndex(i => (i - 1 + filteredCmds.length) % filteredCmds.length)
        return
      }
      if (e.key === 'Enter') {
        e.preventDefault()
        applyCommand(filteredCmds[cmdIndex])
        return
      }
      if (e.key === 'Escape') {
        e.preventDefault()
        setInput('')
        return
      }
      if (e.key === 'Tab') {
        e.preventDefault()
        setInput(filteredCmds[cmdIndex].name)
        return
      }
    }
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      sendMessage()
    }
  }

  return (
    <div className="terminal-root">
      {/* Scanline overlay */}
      <div className="scanlines" />

      {/* Titlebar */}
      <div className="titlebar">
        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          <div className="wm-dots">
            <div className="wm-dot" style={{ background: 'var(--red)' }} />
            <div className="wm-dot" style={{ background: 'var(--amber)' }} />
            <div className="wm-dot" style={{ background: 'var(--green)' }} />
          </div>
          <span style={{ color: 'var(--text)', fontWeight: 600, fontSize: 12, letterSpacing: '0.08em' }}>
            LIHME
          </span>
          <span style={{ color: 'var(--dim)', fontSize: 11 }}>//</span>
          <span style={{ color: 'var(--muted)', fontSize: 11, letterSpacing: '0.04em' }}>
            memory-engine v1.0
          </span>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <span style={{ color: 'var(--dim)', fontSize: 10, letterSpacing: '0.06em' }}>session</span>
          <span style={{ color: 'var(--green)', fontSize: 10, letterSpacing: '0.04em' }}>
            {sessionId.slice(0, 28)}
          </span>
          {memoryCount > 0 && (
            <span className="mem-badge">
              {memoryCount} mem
            </span>
          )}
        </div>
      </div>

      {/* App body */}
      <div className="app-body">
        {/* Chat column */}
        <div className="chat-col">
          {/* Messages */}
          <div className="messages">
            {messages.length === 0 && (
              <div style={{
                flex: 1,
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                justifyContent: 'center',
                gap: 8,
                padding: '40px 16px',
              }}>
                <div style={{ color: 'var(--green)', fontSize: 11, opacity: 0.6, letterSpacing: '0.06em' }}>
                  LIHME // LOCAL-FIRST HIERARCHICAL MEMORY ENGINE
                </div>
                <div style={{ color: 'var(--dim)', fontSize: 10, textAlign: 'center', lineHeight: 1.8 }}>
                  Start a conversation.<br />
                  Your AI will remember what matters.
                </div>
                <div style={{ color: 'var(--border)', fontSize: 9, marginTop: 8 }}>
                  &gt; awaiting input_
                  <span style={{ animation: 'blink 1s step-end infinite', display: 'inline-block' }}>█</span>
                </div>
              </div>
            )}

            {messages.map((msg, i) => {
              if (msg.role === 'user') {
                return (
                  <div key={i} className="msg-user">
                    <div className="msg-meta">
                      <span className="msg-tag" style={{ color: 'var(--green)', border: '1px solid rgba(63,185,80,0.3)' }}>
                        &gt; YOU
                      </span>
                      {msg.ts && <span className="msg-ts">{msg.ts}</span>}
                    </div>
                    <div className="msg-content user-content">{msg.content}</div>
                  </div>
                )
              }
              return (
                <div key={i} className="msg-ai">
                  <div className="msg-meta">
                    <span className="msg-tag" style={{ color: 'var(--cyan)', border: '1px solid rgba(88,166,255,0.3)' }}>
                      [LIHME]
                    </span>
                    {msg.ts && <span className="msg-ts">{msg.ts}</span>}
                    {msg.memoriesUsed != null && msg.memoriesUsed > 0 && (
                      <span className="mem-badge">
                        &#10216; {msg.memoriesUsed} mem &#10217;
                      </span>
                    )}
                  </div>
                  <div className="msg-content ai-content">{msg.content}</div>
                </div>
              )
            })}

            {loading && <ThinkingMsg />}
            <div ref={messagesEndRef} />
          </div>

          {/* Command palette */}
          {showPalette && (
            <div className="cmd-palette">
              <div className="cmd-palette-header">
                <span className="cmd-palette-hint">↑↓ navigate · Enter select · Tab complete · Esc dismiss</span>
              </div>
              {filteredCmds.map((cmd, i) => (
                <div
                  key={cmd.name}
                  className={`cmd-item${i === cmdIndex ? ' cmd-item-active' : ''}`}
                  onMouseEnter={() => setCmdIndex(i)}
                  onMouseDown={e => { e.preventDefault(); applyCommand(cmd) }}
                >
                  <span className="cmd-glyph">{cmd.glyph}</span>
                  <span className="cmd-name">{cmd.name}</span>
                  <span className="cmd-desc">{cmd.description}</span>
                </div>
              ))}
            </div>
          )}

          {/* Input row */}
          <div className="chat-input-row">
            <span className="prompt-sym">$</span>
            <textarea
              ref={inputRef}
              value={input}
              onChange={e => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="type a message or / for commands..."
              rows={1}
              className="chat-input"
              style={{ minHeight: 36 }}
            />
            <button
              onClick={sendMessage}
              disabled={loading || !input.trim()}
              className="send-btn"
            >
              EXEC
            </button>
          </div>
        </div>

        {/* Divider */}
        <div className="col-divider" />

        {/* Tree column */}
        <div className="tree-col">
          <TreeView refreshKey={treeRefreshKey} />
        </div>
      </div>

      {/* Status bar */}
      <div className="statusbar">
        LIHME v1.0&nbsp;&nbsp;|&nbsp;&nbsp;LOCAL-FIRST · CPU-ONLY&nbsp;&nbsp;|&nbsp;&nbsp;qwen2.5:7b + nomic-embed-text&nbsp;&nbsp;|&nbsp;&nbsp;&#9679; ONLINE
      </div>
    </div>
  )
}

export default App
