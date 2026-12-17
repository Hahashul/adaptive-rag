import { useEffect, useState } from 'react'
import { api } from './api.js'

const METHODS = ['vector', 'bm25', 'hybrid', 'adaptive']
const pct = (x) => (x == null ? '—' : `${Math.round(x * 100)}%`)

function Bars({ title, rows, format, max }) {
  const top = max ?? Math.max(...rows.map((r) => r.value), 1e-9)
  return (
    <div className="card">
      <h4>{title}</h4>
      {rows.map((r) => (
        <div key={r.label} className="bar-row">
          <span>{r.label}</span>
          <div className="bar"><div className={`fill ${r.label}`} style={{ width: `${(r.value / top) * 100}%` }} /></div>
          <b>{format(r.value)}</b>
        </div>
      ))}
    </div>
  )
}

export default function Scores({ collection, collections }) {
  const [data, setData] = useState(null)
  const [split, setSplit] = useState('test')
  useEffect(() => { api.scores().then(setData).catch(() => setData({})) }, [])
  const builtin = collections.find((c) => c.builtin)?.name
  if (collection !== 'all' && collection !== builtin) {
    return <div className="page-wide"><h2>Scores</h2><div className="state calm"><b>No evaluation yet</b>
      <p>Scores come from hand-written questions with known answers. Only the built-in {builtin || 'collection'} has them, so nothing is shown for “{collection}” rather than made-up numbers.</p></div></div>
  }
  if (!data) return <div className="page-wide"><p className="muted">Loading scores…</p></div>
  const s = data[split]
  if (!s) return <div className="page-wide"><h2>Scores</h2><div className="state calm"><b>No evaluation has been run yet.</b></div></div>
  const vs = s.adaptive_vs_best_fixed || {}
  const ra = s.router_accuracy
  return (
    <div className="page-wide">
      <div className="title-row">
        <h2>Scores <small className="muted">· {builtin}, hand-written questions</small></h2>
        <div className="segmented">{Object.keys(data).filter((k) => data[k]?.adaptive).map((k) => (
          <button key={k} className={k === split ? 'active' : ''} onClick={() => setSplit(k)}>{k}</button>))}</div>
      </div>
      <div className="cards">
        <div className="card metric"><small>Adaptive hit@5</small><b>{pct(s.adaptive['hit@5'])}</b><span>best fixed ({vs.best_fixed}) {pct(vs['best_fixed_hit@5'])}</span></div>
        <div className="card metric"><small>Adaptive MRR</small><b>{s.adaptive.mrr.toFixed(2)}</b><span>best fixed {vs.best_fixed_mrr?.toFixed(2)} · oracle {vs.oracle_mrr?.toFixed(2)}</span></div>
        <div className="card metric"><small>Not-found accuracy</small><b>{pct(s.not_found?.accuracy)}</b><span>{s.not_found ? `${s.not_found.n} out-of-scope questions` : 'not run'}</span></div>
        {ra && <div className="card metric"><small>Router agreement</small><b>{pct(ra.accuracy)}</b><span>{ra.correct}/{ra.n} with hand labels</span></div>}
      </div>
      <div className="grid">
        <Bars title="hit@5 (answer in top 5)" rows={METHODS.map((m) => ({ label: m, value: s[m]['hit@5'] }))} format={pct} max={1} />
        <Bars title="MRR (how high the answer ranks)" rows={METHODS.map((m) => ({ label: m, value: s[m].mrr }))} format={(v) => v.toFixed(2)} max={1} />
        <Bars title="Mean response time" rows={METHODS.map((m) => ({ label: m, value: s[m].mean_ms }))} format={(v) => `${v.toFixed(0)} ms`} />
        {s.by_type && (
          <div className="card">
            <h4>hit@5 by question type</h4>
            <table className="mini">
              <thead><tr><th>type</th><th>n</th>{METHODS.map((m) => <th key={m}>{m}</th>)}</tr></thead>
              <tbody>{Object.entries(s.by_type).map(([t, r]) => (
                <tr key={t}><td>{t}</td><td>{r.n}</td>{METHODS.map((m) => <td key={m} className={r[m] < 1 ? 'warn' : ''}>{pct(r[m])}</td>)}</tr>))}</tbody>
            </table>
          </div>
        )}
      </div>
      {ra?.note && <p className="muted small">{ra.note}</p>}
      {s.per_question && (
        <div className="card">
          <h4>Every question <small className="muted">(misses highlighted; numbers are the rank of the right passage)</small></h4>
          <div className="table-scroll">
            <table className="mini">
              <thead><tr><th>question</th><th>type</th><th>strategy</th>{METHODS.map((m) => <th key={m}>{m}</th>)}<th>ms</th></tr></thead>
              <tbody>{s.per_question.map((r, i) => (
                <tr key={i} className={r.hit === false ? 'miss' : ''}>
                  <td>{r.question}</td><td>{r.type}</td><td title={r.reason}>{r.strategy}</td>
                  {METHODS.map((m) => <td key={m}>{r.ranks?.[m] ?? '—'}</td>)}<td>{r.ms?.toFixed(0)}</td>
                </tr>))}</tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}
