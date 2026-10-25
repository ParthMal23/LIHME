import { useState } from 'react'
import { Handle, Position, type NodeProps } from '@xyflow/react'

interface HMemNodeData {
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

const LAYER_BADGES: Record<string, string> = {
  domain:   'D',
  category: 'C',
  trace:    'T',
  episode:  'E',
}

export function HMemNode({ data }: NodeProps) {
  const d = data as unknown as HMemNodeData
  const [hovered, setHovered] = useState(false)
  const isHighlighted = d.highlighted === true
  const hasActive = d.hasActiveHighlight === true
  const isEpisode = d.layer === 'episode'

  // Determine visual state
  const isDimmed = hasActive && !isHighlighted
  const isGlowing = hasActive && isHighlighted
  const isNormal = !hasActive

  let containerStyle: React.CSSProperties = {
    transition: 'all 0.4s ease',
    padding: '8px 10px',
    borderRadius: 4,
    minWidth: 80,
    maxWidth: 200,
    position: 'relative',
  }

  let labelStyle: React.CSSProperties = {
    fontSize: 11,
    fontWeight: 500,
    whiteSpace: 'nowrap',
    overflow: 'hidden',
    textOverflow: 'ellipsis',
  }

  let badgeStyle: React.CSSProperties = {
    fontSize: 9,
    fontWeight: 700,
    padding: '1px 4px',
    borderRadius: 2,
    letterSpacing: '0.06em',
  }

  let layerNameStyle: React.CSSProperties = {
    fontSize: 9,
    textTransform: 'uppercase',
    letterSpacing: '0.08em',
  }

  if (isDimmed) {
    containerStyle = {
      ...containerStyle,
      opacity: 0.15,
      background: '#020409',
      border: '1px solid #21262d',
    }
    labelStyle = { ...labelStyle, color: '#30363d' }
    badgeStyle = { ...badgeStyle, background: '#21262d', color: '#30363d' }
    layerNameStyle = { ...layerNameStyle, color: '#30363d' }
  } else if (isGlowing) {
    containerStyle = {
      ...containerStyle,
      opacity: 1,
      background: 'transparent',
      border: '1.5px solid #3fb950',
      boxShadow: '0 0 10px rgba(63,185,80,0.4), 0 0 24px rgba(63,185,80,0.2)',
      transform: 'scale(1.05)',
      animation: 'pulse-glow 2s ease-in-out infinite',
      zIndex: 10,
    }
    labelStyle = { ...labelStyle, color: '#56d364' }
    badgeStyle = { ...badgeStyle, background: 'rgba(63,185,80,0.2)', color: '#3fb950', border: '1px solid #3fb950' }
    layerNameStyle = { ...layerNameStyle, color: '#3fb950' }
  } else if (isNormal) {
    // Normal state: subdued but clean
    const borderColor = `${d.color}50`
    containerStyle = {
      ...containerStyle,
      opacity: 1,
      background: '#0d1117',
      border: `1px solid ${borderColor}`,
    }
    labelStyle = { ...labelStyle, color: '#8b949e' }
    badgeStyle = { ...badgeStyle, background: `${d.color}25`, color: d.color }
    layerNameStyle = { ...layerNameStyle, color: '#484f58' }
  }

  const tooltipBorderColor = isGlowing ? '#3fb950' : '#30363d'

  return (
    <div
      style={{ ...containerStyle, position: 'relative' }}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
    >
      {/* Hover tooltip */}
      {hovered && !isDimmed && (
        <div style={{
          position: 'absolute',
          bottom: 'calc(100% + 8px)',
          left: '50%',
          transform: 'translateX(-50%)',
          zIndex: 9999,
          background: '#0d1117',
          border: `1px solid ${tooltipBorderColor}`,
          borderRadius: 4,
          padding: '8px 10px',
          minWidth: 200,
          maxWidth: 280,
          boxShadow: '0 4px 20px rgba(0,0,0,0.6)',
          fontFamily: 'var(--font)',
          fontSize: 10,
          pointerEvents: 'none',
          animation: 'appear 0.12s ease forwards',
        }}>
          {/* Header */}
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 6, paddingBottom: 5, borderBottom: '1px solid #21262d' }}>
            <span style={{ background: `${d.color}25`, color: d.color, border: `1px solid ${d.color}60`, padding: '1px 5px', borderRadius: 2, fontSize: 9, fontWeight: 700, letterSpacing: '0.06em' }}>
              {d.layer.toUpperCase()}
            </span>
            <span style={{ color: '#58a6ff', fontWeight: 600, letterSpacing: '0.04em' }}>#{d.nodeId}</span>
            <span style={{ color: '#484f58', fontSize: 9 }}>·</span>
            <span style={{ color: '#8b949e', fontSize: 9, letterSpacing: '0.03em', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', maxWidth: 140 }}>{d.label}</span>
          </div>

          {/* Content */}
          {d.fullContent && d.fullContent !== d.label && (
            <div style={{ marginBottom: 6 }}>
              <div style={{ color: '#484f58', fontSize: 9, letterSpacing: '0.06em', marginBottom: 2 }}>CONTENT</div>
              <div style={{ color: '#8b949e', lineHeight: 1.5, whiteSpace: 'pre-wrap', wordBreak: 'break-word', maxHeight: 80, overflow: 'hidden' }}>
                {d.fullContent.length > 160 ? d.fullContent.slice(0, 160) + '…' : d.fullContent}
              </div>
            </div>
          )}

          {/* Meta row */}
          <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap' }}>
            <div>
              <span style={{ color: '#484f58', fontSize: 9, letterSpacing: '0.06em' }}>ID </span>
              <span style={{ color: '#58a6ff' }}>#{d.nodeId}</span>
            </div>
            <div>
              <span style={{ color: '#484f58', fontSize: 9, letterSpacing: '0.06em' }}>IMP </span>
              <span style={{ color: '#e3b341' }}>{d.importance.toFixed(2)}</span>
            </div>
            {(d.childCount ?? 0) > 0 && (
              <div>
                <span style={{ color: '#484f58', fontSize: 9, letterSpacing: '0.06em' }}>CHILDREN </span>
                <span style={{ color: '#3fb950' }}>{d.childCount}</span>
              </div>
            )}
          </div>

          {/* Parent */}
          {d.parentLabel && (
            <div style={{ marginTop: 5, paddingTop: 5, borderTop: '1px solid #21262d' }}>
              <span style={{ color: '#484f58', fontSize: 9, letterSpacing: '0.06em' }}>PARENT </span>
              <span style={{ color: '#8b949e' }}>{d.parentLabel}</span>
            </div>
          )}

          {/* Tooltip arrow */}
          <div style={{
            position: 'absolute',
            bottom: -5,
            left: '50%',
            transform: 'translateX(-50%)',
            width: 8,
            height: 8,
            background: '#0d1117',
            border: `1px solid ${tooltipBorderColor}`,
            borderTop: 'none',
            borderLeft: 'none',
            rotate: '45deg',
          }} />
        </div>
      )}

      <Handle
        type="target"
        position={Position.Top}
        className="!bg-[#30363d] !w-1.5 !h-1.5"
      />

      <div style={{ display: 'flex', alignItems: 'center', gap: 5, marginBottom: 3 }}>
        <span style={badgeStyle}>
          {LAYER_BADGES[d.layer] || '?'}
        </span>
        <span style={layerNameStyle}>{d.layer}</span>
      </div>

      <div style={labelStyle} title={d.fullContent}>
        {d.label}
      </div>

      {isEpisode && isGlowing && (
        <div style={{
          marginTop: 4,
          fontSize: 9,
          color: '#3fb950',
          letterSpacing: '0.04em',
        }}>
          SCORE:{d.importance.toFixed(2)}
        </div>
      )}

      {isEpisode && isNormal && (
        <div style={{
          marginTop: 3,
          fontSize: 9,
          color: '#484f58',
        }}>
          imp: {d.importance.toFixed(1)}
        </div>
      )}

      <Handle
        type="source"
        position={Position.Bottom}
        className="!bg-[#30363d] !w-1.5 !h-1.5"
      />
    </div>
  )
}
