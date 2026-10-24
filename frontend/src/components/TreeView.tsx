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
  hasActiveHighlight?: boolean
  parentLabel?: string
  childCount?: number
}

const LAYER_SHORT: Record<string, string> = {
  domain:   'D',
  category: 'C',
  trace:    'T',
  episode:  'E',
}

export function TreeView({ refreshKey = 0 }: TreeViewProps) {
  const [nodes, setNodes, onNodesChange] = useNodesState<Node<HMemNodeData>>([])
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>([])
  const [stats, setStats] = useState<TreeStats>({})
  const [loading, setLoading] = useState(true)
  const [refreshing, setRefreshing] = useState(false)
  const [highlightedIds, setHighlightedIds] = useState<Set<string>>(new Set())
  const [showTrace, setShowTrace] = useState(true)

  const fetchTree = useCallback(async () => {
    setLoading(prev => prev || nodes.length === 0)
    setRefreshing(true)
    try {
      const res = await fetch(`/tree?t=${Date.now()}`, { cache: 'no-store' })
      const data = await res.json()
      const rawNodes: Node<HMemNodeData>[] = data.nodes
      const rawEdges: Edge[] = data.edges

      // Build parent label + child count from edges
      const parentMap = new Map<string, string>()   // nodeId -> parent nodeId
      const childCount = new Map<string, number>()  // nodeId -> count
      for (const e of rawEdges) {
        parentMap.set(e.target, e.source)
        childCount.set(e.source, (childCount.get(e.source) ?? 0) + 1)
      }
      const labelById = new Map(rawNodes.map(n => [n.id, n.data.label]))
      const enriched = rawNodes.map(n => ({
        ...n,
        data: {
          ...n.data,
          parentLabel: parentMap.has(n.id) ? labelById.get(parentMap.get(n.id)!) : undefined,
          childCount: childCount.get(n.id) ?? 0,
        },
      }))

      setNodes(enriched)
      setEdges(rawEdges)
      setStats(data.stats)
    } catch (err) {
      // silent — tree is non-critical
      void err
    } finally {
      setLoading(false)
      setRefreshing(false)
    }
  }, [nodes.length, setNodes, setEdges])

  useEffect(() => {
    fetchTree()
  }, [fetchTree, refreshKey])

  // Update node highlighting + hasActiveHighlight flag
  useEffect(() => {
    setNodes(prev =>
      prev.map(node => ({
        ...node,
        data: {
          ...node.data,
          highlighted: highlightedIds.has(node.id),
          hasActiveHighlight: highlightedIds.size > 0,
        },
      }))
    )
  }, [highlightedIds, setNodes])

  // Update edge highlighting
  useEffect(() => {
    setEdges(prev =>
      prev.map(edge => {
        const isPath =
          highlightedIds.has(edge.source) || highlightedIds.has(edge.target)

        if (highlightedIds.size === 0) {
          return {
            ...edge,
            animated: false,
            style: { stroke: '#30363d', strokeWidth: 1 },
          }
        }

        return {
          ...edge,
          animated: isPath,
          style: {
            stroke: isPath ? '#3fb950' : '#21262d',
            strokeWidth: isPath ? 2 : 0.5,
          },
        }
      })
    )
  }, [highlightedIds, setEdges])

  const handleHighlight = useCallback((ids: Set<string>) => {
    setHighlightedIds(ids)
  }, [])

  const handleNodeMouseEnter = useCallback((_: React.MouseEvent, node: Node) => {
    setNodes(prev => prev.map(n => ({ ...n, zIndex: n.id === node.id ? 1000 : 0 })))
  }, [setNodes])

  const handleNodeMouseLeave = useCallback(() => {
    setNodes(prev => prev.map(n => ({ ...n, zIndex: 0 })))
  }, [setNodes])

  const statEntries = Object.entries(stats)

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%', background: 'var(--bg)' }}>
      {/* Stats + controls bar */}
      <div style={{
        height: 40,
        flexShrink: 0,
        display: 'flex',
        alignItems: 'center',
        gap: 8,
        padding: '0 12px',
        background: 'var(--surface)',
        borderBottom: '1px solid var(--border-dim)',
      }}>
        {statEntries.map(([layer, count]) => (
          <div
            key={layer}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 4,
              fontSize: 10,
              fontWeight: 600,
              color: 'var(--green)',
              border: '1px solid var(--border-dim)',
              padding: '2px 7px',
              borderRadius: 2,
              letterSpacing: '0.04em',
            }}
          >
            <span style={{ color: 'var(--dim)' }}>{LAYER_SHORT[layer] ?? layer.toUpperCase()}:</span>
            {count}
          </div>
        ))}

        <div style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: 8 }}>
          <button
            onClick={fetchTree}
            disabled={refreshing}
            style={{
              background: 'transparent',
              border: '1px solid var(--border)',
              color: refreshing ? 'var(--dim)' : 'var(--muted)',
              fontFamily: 'var(--font)',
              fontSize: 10,
              fontWeight: 600,
              letterSpacing: '0.08em',
              padding: '3px 10px',
              borderRadius: 2,
              cursor: refreshing ? 'not-allowed' : 'pointer',
              transition: 'all 0.2s ease',
            }}
          >
            {refreshing ? '...' : '\u21BB REFRESH'}
          </button>

          <button
            onClick={() => setShowTrace(v => !v)}
            style={{
              background: showTrace ? 'rgba(63,185,80,0.1)' : 'transparent',
              border: `1px solid ${showTrace ? 'var(--green)' : 'var(--border)'}`,
              color: showTrace ? 'var(--green)' : 'var(--muted)',
              fontFamily: 'var(--font)',
              fontSize: 10,
              fontWeight: 600,
              letterSpacing: '0.08em',
              padding: '3px 10px',
              borderRadius: 2,
              cursor: 'pointer',
              transition: 'all 0.2s ease',
            }}
          >
            TRACE {showTrace ? '\u25B2' : '\u25BC'}
          </button>
        </div>
      </div>

      {/* Tree canvas */}
      <div style={{ flex: 1, minHeight: 0, position: 'relative' }}>
        {loading ? (
          <div style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            height: '100%',
            color: 'var(--dim)',
            fontSize: 11,
            letterSpacing: '0.06em',
          }}>
            loading tree_
          </div>
        ) : nodes.length === 0 ? (
          <div style={{
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            justifyContent: 'center',
            height: '100%',
            gap: 8,
          }}>
            <div style={{ color: 'var(--dim)', fontSize: 11, letterSpacing: '0.06em' }}>
              no memory nodes
            </div>
            <div style={{ color: 'var(--border)', fontSize: 10 }}>
              chat with the AI to build the memory tree
            </div>
          </div>
        ) : (
          <ReactFlow
            nodes={nodes}
            edges={edges}
            onNodesChange={onNodesChange}
            onEdgesChange={onEdgesChange}
            nodeTypes={nodeTypes}
            onNodeMouseEnter={handleNodeMouseEnter}
            onNodeMouseLeave={handleNodeMouseLeave}
            fitView
            fitViewOptions={{ padding: 0.3 }}
            minZoom={0.3}
            maxZoom={2}
            proOptions={{ hideAttribution: true }}
            style={{ background: 'var(--bg)' }}
          >
            <Background color="#1c2128" gap={28} size={0.8} />
            <Controls
              className="!bg-[#0d1117] !border-[#30363d] !shadow-none"
              showInteractive={false}
            />
          </ReactFlow>
        )}
      </div>

      {/* Collapsible trace panel */}
      {showTrace && (
        <div style={{
          height: 300,
          flexShrink: 0,
          borderTop: '1px solid var(--border)',
          background: 'var(--surface)',
          overflow: 'hidden',
        }}>
          <TracePanel onHighlight={handleHighlight} onTreeRefresh={fetchTree} />
        </div>
      )}
    </div>
  )
}
