import { Handle, Position, type NodeProps } from '@xyflow/react'

interface HMemNodeData {
  label: string
  layer: string
  fullContent: string
  importance: number
  color: string
  nodeId: number
  highlighted?: boolean
}

const LAYER_ICONS: Record<string, string> = {
  domain: 'D',
  category: 'C',
  trace: 'T',
  episode: 'E',
}

export function HMemNode({ data }: NodeProps) {
  const d = data as unknown as HMemNodeData
  const isHighlighted = d.highlighted
  const isEpisode = d.layer === 'episode'

  return (
    <div
      className={`
        px-3 py-2 rounded-lg border text-xs min-w-[80px] max-w-[200px]
        transition-all duration-500
        ${isHighlighted
          ? 'border-amber-400 shadow-lg shadow-amber-400/30 scale-110 z-10'
          : 'border-zinc-700 shadow-md'
        }
      `}
      style={{
        background: isHighlighted ? `${d.color}40` : '#18181b',
        borderColor: isHighlighted ? '#fbbf24' : d.color,
      }}
    >
      <Handle type="target" position={Position.Top} className="!bg-zinc-600 !w-2 !h-2" />

      <div className="flex items-center gap-1.5 mb-1">
        <span
          className="text-[10px] font-bold px-1.5 py-0.5 rounded"
          style={{ background: d.color, color: '#fff' }}
        >
          {LAYER_ICONS[d.layer] || '?'}
        </span>
        <span className="text-zinc-400 text-[10px] uppercase tracking-wide">
          {d.layer}
        </span>
      </div>

      <div className="text-zinc-200 font-medium truncate" title={d.fullContent}>
        {d.label}
      </div>

      {isEpisode && (
        <div className="mt-1 text-[10px] text-zinc-500">
          imp: {d.importance.toFixed(1)}
        </div>
      )}

      <Handle type="source" position={Position.Bottom} className="!bg-zinc-600 !w-2 !h-2" />
    </div>
  )
}
