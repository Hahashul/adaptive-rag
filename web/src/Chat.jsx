import { useEffect, useRef, useState } from 'react'
import { AlertTriangle, ArrowUp, ArrowUpRight, BookOpen, Check, Copy, ThumbsDown, ThumbsUp } from 'lucide-react'
import { api } from './api.js'

const squeeze = (s) => (s || '').replace(/\s+/g, '').toLowerCase()

// The passage behind a cited (file, page): the retrieved chunk with the same file and page.
export function sourceOf(res, s) {
  const chunk = (res.chunks || []).find((c) => c.file === s.file && c.page === s.page && (!s.collection || c.collection === s.collection)) || {}
  const collection = s.collection || chunk.collection || (res.collection !== 'all' ? res.collection : null)
  return { collection, file: s.file, page: s.page, text: s.span || s.text || chunk.text || '', label: s.label || `${s.file}, p.${s.page}` }
}

function Typewriter({ text, animate, children }) {
  const words = text.split(' ')
  const [n, setN] = useState(animate ? 0 : words.length)
  useEffect(() => {
    if (n >= words.length) return
    const step = Math.max(1, Math.ceil(words.length / 90)) // whole answer in about 1.5 s
    const t = setTimeout(() => setN(n + step), 16)
    return () => clearTimeout(t)
  }, [n, words.length])
  return n >= words.length ? children : <p className="answer-text">{words.slice(0, n).join(' ')}<span className="caret" /></p>
}

function AnswerText({ res, open }) {
  const sources = res.sources || []
  const find = (label) => sources.find((s) => squeeze(s.label) === squeeze(label) || squeeze(`${s.file} p.${s.page}`) === squeeze(label))
  return (
    <p className="answer-text">
      {res.answer.split(/(\[[^\]]+\])/).map((part, i) => {
        const s = part.startsWith('[') && find(part.slice(1, -1))
        return s ? <button key={i} className="chip" onClick={() => open(sourceOf(res, s))}>{s.label}</button> : part
      })}
    </p>
  )
}

// A {file, page, span} from the engine (verification source or conflict side) as something the source panel can open.
const spanSource = (res, s, span) => sourceOf(res, { file: s.file, page: s.page, collection: s.collection, text: span.text })

function Sentences({ res, open }) {
  return (
    <p className="answer-text">
      {res.verification.map((s, i) => s.source && s.span
        ? <button key={i} className={`sentence ${s.supported ? 'ok' : 'bad'}`} title={s.supported ? 'Supported by the source. Click to see it.' : 'Not supported by the sources. Click to see the closest passage.'}
            onClick={() => open(spanSource(res, s.source, s.span))}>{s.sentence}</button>
        : <span key={i} className="sentence bad" title="Not supported by the sources">{s.sentence}</span>)}
      {res.sources?.map((s, i) => <button key={`s${i}`} className="chip" onClick={() => open(sourceOf(res, s))}>{s.label}</button>)}
    </p>
  )
}

function Conflicts({ res, open }) {
  return res.conflicts.map((c, i) => (
    <div key={i} className="contradiction">
      <b><AlertTriangle />The sources disagree{c.reason ? `: ${c.reason}` : ''}</b>
      <div className="sides">
        {[c.a, c.b].map((side, j) => (
          <button key={j} className="side" onClick={() => open(spanSource(res, side, side.span))}>
            <small>{side.file}, p.{side.page}</small>
            <span>“{side.span.text}”</span>
          </button>
        ))}
      </div>
    </div>
  ))
}

function Details({ res, open }) {
  const route = res.route || {}
  return (
    <details className="details">
      <summary>How it thought</summary>
      <p><b>Strategy:</b> {route.strategy || res.method} <span className="muted">({res.method})</span>
        {route.confidence != null && <span className="muted"> · confidence {Math.round(route.confidence * 100)}%</span>}</p>
      {route.reason && <p><b>Why:</b> {route.reason}</p>}
      {res.query && res.query !== res.question && <p><b>Searched for:</b> {res.query}</p>}
      {res.trace?.length > 0 && (
        <div>
          <b>Retrieval attempts</b>
          <ol className="trace">
            {res.trace.map((t, i) => (
              <li key={i}><span className="method">{t.method}</span><span>{t.query}</span>
                {t.score != null && <span className="muted">score {t.score.toFixed(1)}</span>}
                <span className={t.verdict === 'pass' ? 'ok' : 'bad'}>{{ pass: 'good match', weak: 'weak, retried', refuse: 'weak, gave up' }[t.verdict] || t.verdict}</span></li>
            ))}
          </ol>
        </div>
      )}
      {res.chunks?.length > 0 && <b>Top passages</b>}
      {res.chunks?.map((c, i) => (
        <button key={i} className="passage" onClick={() => open(sourceOf(res, c))}>
          <span className="rank">#{i + 1}</span>
          <span className="where">{c.collection ? `${c.collection} · ` : ''}{c.file}, p.{c.page}{c.article ? ` · Art. ${c.article}` : ''}</span>
          <span className="score">{Number(c.score).toFixed(3)}</span>
          <span className="text">{c.text.slice(0, 220)}…</span>
        </button>
      ))}
    </details>
  )
}

function Answer({ msg, collection, open, fresh }) {
  const { res, question } = msg
  const [thumb, setThumb] = useState(msg.thumb)
  const [copied, setCopied] = useState(false)
  if (res.error) {
    const hint = { busy: 'The model is busy. Wait a minute and ask again.', key: 'The server has no model key. Ask the admin to set GEMINI_API_KEY.' }[res.error.kind]
    return <div className="state error"><b>Could not answer</b><p>{res.error.message}</p>{hint && <small>{hint}</small>}</div>
  }
  if (res.method === 'none') return <p className="answer-text">{res.answer}</p>
  if (!res.found) {
    return <div className="state calm"><b>Not found in the documents</b><p>I could not find this in {collection === 'all' ? 'your documents' : collection}. Try other words or another collection.</p>
      {(res.chunks?.length > 0 || res.trace?.length > 0) && <Details res={res} open={open} />}</div>
  }
  const rate = (t) => { setThumb(t); api.feedback({ question, collection, method: res.method, thumb: t }).catch(() => {}) }
  const copy = () => navigator.clipboard.writeText(res.answer).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1200) })
  return (
    <>
      {res.corrected_query && <p className="muted small">Showing results for <i>{res.corrected_query}</i></p>}
      {res.verification?.length
        ? <Sentences res={res} open={open} />
        : <Typewriter text={res.answer} animate={fresh} key={msg.id}><AnswerText res={res} open={open} /></Typewriter>}
      {res.conflicts?.length > 0 && <Conflicts res={res} open={open} />}
      <div className="badges">
        <span className="badge accent">{res.route?.strategy || res.method}</span>
        <span className="badge">{Math.round(res.elapsed_ms)} ms</span>
        <span className="badge">{res.collection === 'all' ? 'All documents' : res.collection}</span>
        <span className="spacer" />
        <button className="icon" title="Copy answer" onClick={copy}>{copied ? <Check /> : <Copy />}</button>
        <button className={`icon ${thumb === 'up' ? 'on' : ''}`} title="Helpful" onClick={() => rate('up')}><ThumbsUp /></button>
        <button className={`icon ${thumb === 'down' ? 'on' : ''}`} title="Not helpful" onClick={() => rate('down')}><ThumbsDown /></button>
      </div>
      {res.related_articles?.length > 0 && (
        <p className="related">Related: {res.related_articles.map((r, i) => (
          <button key={i} className="chip subtle" onClick={() => open(sourceOf(res, r))}>{r.label}{r.title ? ` · ${r.title}` : ''}</button>))}</p>
      )}
      <Details res={res} open={open} />
    </>
  )
}

export default function Chat({ chat, collection, collections, settings, update, openSource }) {
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [suggestions, setSuggestions] = useState([])
  const [freshId, setFreshId] = useState(null) // only the answer that just arrived types itself out
  const end = useRef(null)
  const info = collections.find((c) => c.name === collection)

  useEffect(() => { api.suggestions(collection).then(setSuggestions).catch(() => setSuggestions([])) }, [collection])
  useEffect(() => { end.current?.scrollIntoView({ behavior: 'smooth' }) }, [chat.messages.length, busy])

  const ask = async (question) => {
    question = question.trim()
    if (!question || busy) return
    setInput('')
    setBusy(true)
    const history = chat.messages.filter((m) => m.role === 'user').map((m) => m.text)
    update((c) => ({ ...c, title: c.messages.length ? c.title : question.slice(0, 48), messages: [...c.messages, { role: 'user', text: question }] }))
    let res
    try {
      res = await api.ask({ question, collection, history, mode: settings.mode, rerank: settings.rerank })
    } catch (e) {
      res = { error: { kind: 'other', message: e.message } }
    }
    res.question = question
    const id = crypto.randomUUID()
    setFreshId(id)
    update((c) => ({ ...c, messages: [...c.messages, { role: 'assistant', id, question, res }] }))
    setBusy(false)
  }
  return (
    <div className="chat">
      <div className="messages">
        {!chat.messages.length && (
          <div className="empty">
            <h1>Ask a question, see <mark>the line that answers it</mark></h1>
            <p className="muted">
              Asking <b>{collection === 'all' ? 'All documents' : collection}</b>
              {info?.chunks ? ` · ${info.chunks} chunks · ${info.files?.length || 0} file${info.files?.length === 1 ? '' : 's'}` : ''}
            </p>
            <div className="suggestions">
              {suggestions.map((q) => <button key={q} onClick={() => ask(q)}>{q}<ArrowUpRight /></button>)}
            </div>
          </div>
        )}
        {chat.messages.map((m, i) => m.role === 'user'
          ? <div key={i} className="msg user"><div className="bubble">{m.text}</div></div>
          : <div key={i} className="msg bot"><div className="avatar"><BookOpen /></div><div className="body">
              <Answer msg={m} collection={m.res.collection || collection} open={openSource} fresh={m.id === freshId} />
            </div></div>)}
        {busy && <div className="msg bot"><div className="avatar"><BookOpen /></div><div className="body thinking"><span className="dots"><i /><i /><i /></span> Searching the documents…</div></div>}
        <div ref={end} />
      </div>
      <form className="composer" onSubmit={(e) => { e.preventDefault(); ask(input) }}>
        <textarea value={input} rows={1} placeholder={`Ask ${collection === 'all' ? 'your documents' : collection}…`} aria-label="Question"
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); ask(input) } }} />
        <button type="submit" disabled={busy || !input.trim()} aria-label="Send"><ArrowUp /></button>
      </form>
    </div>
  )
}
