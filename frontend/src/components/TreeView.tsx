import { useState, useCallback, useEffect } from 'react'
import {
  ReactFlow,
  Background,
  Controls,
  useNodesState,
  useEdgesState,
  type Node,
  type Edge,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import { HMemNode } from './HMemNode'
import { TracePanel } from './TracePanel'

const nodeTypes = { hmemNode: HMemNode }

interface TreeStats {
  domain?: number
  category?: number
  trace?: number
  episode?: number
}

interface TreeViewProps {
  refreshKey?: number
}

type HMemNodeData = {
  label: string
  layer: string
  fullContent: string
  importance: number
  color: string
  nodeId: number
  highlighted?: boolean
}

export function TreeView({ refreshKey = 0 }: TreeViewProps) {
  const [nodes, setNodes, onNodesChange] = useNodesState<Node<HMemNodeData>>([])
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>([])
  const [stats, setStats] = useState<TreeStats>({})
  const [loading, setLoading] = useState(true)
  const [refreshing, setRefreshing] = useState(false)
  const [lastUpdated, setLastUpdated] = useState<string | null>(null)
  const [highlightedIds, setHighlightedIds] = useState<Set<string>>(new Set())

  const fetchTree = useCallback(async () => {
    setLoading(prev => prev || nodes.length === 0)
    setRefreshing(true)
    try {
      const res = await fetch(`/tree?t=${Date.now()}`, { cache: 'no-store' })
      const data = await res.json()
      setNodes(data.nodes)
      setEdges(data.edges)
      setStats(data.stats)
      setLastUpdated(new Date().toLocaleTimeString())
    } catch (err) {
      console.error('Failed to fetch tree:', err)
    } finally {
      setLoading(false)
      setRefreshing(false)
    }
  }, [nodes.length, setNodes, setEdges])

  useEffect(() => {
    fetchTree()
  }, [fetchTree, refreshKey])

  // Update node highlighting when highlightedIds changes
  useEffect(() => {
    setNodes(prev =>
      prev.map(node => ({
        ...node,
        data: {
          ...node.data,
          highlighted: highlightedIds.has(node.id),
        },
      }))
    )
  }, [highlightedIds, setNodes])

  // Update edge highlighting
  useEffect(() => {
    setEdges(prev =>
      prev.map(edge => ({
        ...edge,
        animated: highlightedIds.has(edge.source) || highlightedIds.has(edge.target),
        style: {
          stroke:
            highlightedIds.has(edge.source) || highlightedIds.has(edge.target)
              ? '#fbbf24'
              : '#444',
          strokeWidth:
            highlightedIds.has(edge.source) || highlightedIds.has(edge.target)
              ? 2
              : 1,
        },
      }))
    )
  }, [highlightedIds, setEdges])

  const handleHighlight = useCallback((ids: Set<string>) => {
    setHighlightedIds(ids)
  }, [])

  return (
    <div className="flex h-full">
      {/* Tree panel */}
      <div className="flex-1 relative">
        {/* Stats bar */}
        <div className="absolute top-3 left-3 z-10 flex flex-wrap items-center gap-2">
          {Object.entries(stats).map(([layer, count]) => (
            <div
              key={layer}
              className="bg-zinc-900/90 border border-zinc-700 rounded-lg px-3 py-1.5 text-xs"
            >
              <span className="text-zinc-500 uppercase tracking-wide">{layer}</span>
              <span className="text-zinc-200 font-semibold ml-1.5">{count}</span>
            </div>
          ))}
          <button
            onClick={fetchTree}
            disabled={refreshing}
            className="bg-zinc-900/90 border border-zinc-700 rounded-lg px-3 py-1.5 text-xs text-zinc-400 hover:text-zinc-100 hover:border-zinc-500 transition-colors"
          >
            {refreshing ? 'Refreshing...' : 'Refresh Tree'}
          </button>
          {lastUpdated && (
            <div className="bg-zinc-900/90 border border-zinc-700 rounded-lg px-3 py-1.5 text-xs text-zinc-500">
              Updated {lastUpdated}
            </div>
          )}
        </div>

        {loading ? (
          <div className="flex items-center justify-center h-full text-zinc-500 text-sm">
            Loading tree...
          </div>
        ) : nodes.length === 0 ? (
          <div className="flex items-center justify-center h-full text-zinc-500 text-sm">
            No memories yet. Chat with the AI to build the memory tree.
          </div>
        ) : (
          <ReactFlow
            nodes={nodes}
            edges={edges}
            onNodesChange={onNodesChange}
            onEdgesChange={onEdgesChange}
            nodeTypes={nodeTypes}
            fitView
            fitViewOptions={{ padding: 0.3 }}
            minZoom={0.3}
            maxZoom={2}
            proOptions={{ hideAttribution: true }}
          >
            <Background color="#222" gap={20} />
            <Controls
              className="!bg-zinc-900 !border-zinc-700 !shadow-lg"
              showInteractive={false}
            />
          </ReactFlow>
        )}
      </div>

      {/* Trace panel */}
      <TracePanel onHighlight={handleHighlight} onTreeRefresh={fetchTree} />
    </div>
  )
}
