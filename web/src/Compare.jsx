import { useState } from 'react'
import { api } from './api.js'
import { sourceOf } from './Chat.jsx'

const LABELS = { vector: 'Vector', bm25: 'Keyword (BM25)', hybrid: 'Hybrid', adaptive: 'Adaptive' }

export default function Compare({ collection, settings, openSource }) {
  const [q, setQ] = useState('')
  const [res, setRes] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const run = async (e) => {
    e.preventDefault()
    if (!q.trim()) return
    setBusy(true); setError('')
    try { setRes(await api.compare({ question: q, collection, rerank: settings.rerank })) } catch (err) { setError(err.message) }
    setBusy(false)
  }
  return (
    <div className="page-wide">
      <h2>Compare search methods</h2>
      <p className="muted">One question through every method in <b>{collection === 'all' ? 'All documents' : collection}</b>. Retrieval only, no model call.</p>
      <form className="inline-form" onSubmit={run}>
        <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="e.g. What does Article 21 protect?" aria-label="Question to compare" />
        <button className="primary" disabled={busy}>{busy ? 'Comparing…' : 'Compare'}</button>
      </form>
      {error && <div className="state error">{error}</div>}
      {res && (
        <div className="columns">
          {Object.entries(LABELS).map(([k, label]) => res[k] && (
            <div key={k} className={`column ${k}`}>
              <header><b>{label}</b><span className="badge">{res[k].ms.toFixed(0)} ms</span></header>
              {res[k].method && <small className="muted">router picked <b>{res[k].method}</b></small>}
              {res[k].chunks.length === 0 && <p className="muted">No passages.</p>}
              {res[k].chunks.map((c, i) => (
                <button key={i} className="passage" onClick={() => openSource(sourceOf({ chunks: res[k].chunks, collection }, c))}>
                  <span className="rank">#{i + 1}</span>
                  <span className="where">{c.file}, p.{c.page}{c.article ? ` · Art. ${c.article}` : ''}</span>
                  <span className="score">{Number(c.score).toFixed(3)}</span>
                  <span className="text">{c.text.slice(0, 160)}…</span>
                </button>
              ))}
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
