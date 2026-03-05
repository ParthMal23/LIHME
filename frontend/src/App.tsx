import { useState, useRef, useEffect } from 'react'
import { TreeView } from './components/TreeView'

interface Message {
  role: 'user' | 'assistant'
  content: string
}

type Tab = 'chat' | 'tree'

function generateSessionId() {
  return `session-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
}

function App() {
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [memoryCount, setMemoryCount] = useState(0)
  const [treeRefreshKey, setTreeRefreshKey] = useState(0)
  const [sessionId, setSessionId] = useState(generateSessionId)
  const [activeTab, setActiveTab] = useState<Tab>('chat')
  const messagesEndRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  const startNewSession = () => {
    setSessionId(generateSessionId())
    setMessages([])
    setInput('')
  }

  const sendMessage = async () => {
    const trimmed = input.trim()
    if (!trimmed || loading) return

    const userMsg: Message = { role: 'user', content: trimmed }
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
      const assistantMsg: Message = { role: 'assistant', content: data.reply }
      setMessages(prev => [...prev, assistantMsg])
      setMemoryCount(data.memories_used)
      setTreeRefreshKey(prev => prev + 1)
    } catch {
      setMessages(prev => [
        ...prev,
        { role: 'assistant', content: 'Error: Could not reach the server.' },
      ])
    } finally {
      setLoading(false)
    }
  }

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      sendMessage()
    }
  }

  return (
    <div className="flex flex-col h-screen">
      {/* Header */}
      <header className="flex items-center justify-between px-6 py-3 border-b border-zinc-800 shrink-0">
        <div className="flex items-center gap-6">
          <div>
            <h1 className="text-xl font-semibold text-zinc-100">LIHME</h1>
            <p className="text-xs text-zinc-500">Local Hierarchical Memory Engine</p>
          </div>

          {/* Tab switcher */}
          <div className="flex bg-zinc-900 rounded-lg p-0.5 border border-zinc-800">
            <button
              onClick={() => setActiveTab('chat')}
              className={`px-4 py-1.5 rounded-md text-xs font-medium transition-colors ${
                activeTab === 'chat'
                  ? 'bg-indigo-600 text-white'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              Chat
            </button>
            <button
              onClick={() => setActiveTab('tree')}
              className={`px-4 py-1.5 rounded-md text-xs font-medium transition-colors ${
                activeTab === 'tree'
                  ? 'bg-indigo-600 text-white'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              Memory Tree
            </button>
          </div>
        </div>

        <div className="flex items-center gap-3">
          <div className="text-xs text-zinc-500 bg-zinc-800/50 px-3 py-1.5 rounded-full">
            {memoryCount} memories
          </div>
          {activeTab === 'chat' && (
            <button
              onClick={startNewSession}
              className="text-xs text-zinc-400 hover:text-zinc-100 bg-zinc-800 hover:bg-zinc-700 px-3 py-1.5 rounded-full transition-colors"
            >
              New Session
            </button>
          )}
        </div>
      </header>

      {/* Content */}
      {activeTab === 'chat' ? (
        <div className="flex-1 flex flex-col max-w-3xl w-full mx-auto overflow-hidden">
          {/* Messages */}
          <div className="flex-1 overflow-y-auto px-6 py-4 space-y-4">
            {messages.length === 0 && (
              <div className="flex flex-col items-center justify-center h-full gap-2">
                <p className="text-zinc-600 text-sm">
                  Start a conversation. Your AI will remember what matters.
                </p>
                <p className="text-zinc-700 text-xs">
                  Session: {sessionId.slice(0, 20)}...
                </p>
              </div>
            )}
            {messages.map((msg, i) => (
              <div
                key={i}
                className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
              >
                <div
                  className={`max-w-[80%] px-4 py-2.5 rounded-2xl text-sm leading-relaxed whitespace-pre-wrap ${
                    msg.role === 'user'
                      ? 'bg-indigo-600 text-white rounded-br-md'
                      : 'bg-zinc-800 text-zinc-200 rounded-bl-md'
                  }`}
                >
                  {msg.content}
                </div>
              </div>
            ))}
            {loading && (
              <div className="flex justify-start">
                <div className="bg-zinc-800 text-zinc-400 px-4 py-2.5 rounded-2xl rounded-bl-md text-sm">
                  <span className="animate-pulse">Thinking...</span>
                </div>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>

          {/* Input */}
          <div className="px-6 py-4 border-t border-zinc-800">
            <div className="flex gap-3">
              <textarea
                value={input}
                onChange={e => setInput(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="Type a message..."
                rows={1}
                className="flex-1 bg-zinc-800/50 border border-zinc-700 rounded-xl px-4 py-3 text-sm text-zinc-100 placeholder-zinc-500 resize-none focus:outline-none focus:border-indigo-500 transition-colors"
              />
              <button
                onClick={sendMessage}
                disabled={loading || !input.trim()}
                className="bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 disabled:hover:bg-indigo-600 text-white px-5 py-3 rounded-xl text-sm font-medium transition-colors"
              >
                Send
              </button>
            </div>
          </div>
        </div>
      ) : (
        <div className="flex-1 overflow-hidden">
          <TreeView refreshKey={treeRefreshKey} />
        </div>
      )}
    </div>
  )
}

export default App
