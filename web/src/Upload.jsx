import { useState } from 'react'
import { X } from 'lucide-react'
import { api } from './api.js'

const MAX_MB = 50 // same cap as the server (server/api.py MAX_UPLOAD_MB)
const OK = /\.(pdf|docx|txt|md)$/i

export default function Upload({ onClose, onDone }) {
  const [name, setName] = useState('')
  const [files, setFiles] = useState([])
  const [drag, setDrag] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [skipped, setSkipped] = useState([])
  const total = files.reduce((n, f) => n + f.size, 0)

  const add = (list) => {
    const picked = [...list]
    const bad = picked.filter((f) => !OK.test(f.name))
    setError(bad.length ? `Skipped ${bad.map((f) => f.name).join(', ')}: only PDF, DOCX, TXT and MD.` : '')
    setFiles((fs) => [...fs, ...picked.filter((f) => OK.test(f.name))])
  }
  const submit = async (e) => {
    e.preventDefault()
    if (!name.trim()) return setError('A collection needs a name.')
    if (!files.length) return setError('Add at least one file.')
    if (total > MAX_MB * 1024 * 1024) return setError(`Uploads are limited to ${MAX_MB} MB in total. Remove some files.`)
    setBusy(true)
    setError('')
    try {
      const res = await api.addCollection(name.trim(), files)
      if (res.skipped?.length) { setSkipped(res.skipped); setBusy(false); setFiles([]); setName(res.name); return }
      onDone(res.name)
    } catch (err) {
      setError(err.message)
      setBusy(false)
    }
  }

  if (skipped.length) {
    return (
      <div className="modal-wrap"><div className="modal">
        <h3>Collection added, with warnings</h3>
        <ul className="skipped">{skipped.map((s) => <li key={s.file}><b>{s.file}</b>: {s.error}</li>)}</ul>
        <button className="primary" onClick={() => onDone(name)}>OK</button>
      </div></div>
    )
  }
  return (
    <div className="modal-wrap" onClick={(e) => e.target === e.currentTarget && !busy && onClose()}>
      <form className="modal" onSubmit={submit}>
        <h3>Add documents</h3>
        <label>Collection name
          <input value={name} maxLength={60} placeholder="e.g. Policy Handbook" onChange={(e) => setName(e.target.value)} disabled={busy} autoFocus />
        </label>
        <label className={`drop ${drag ? 'over' : ''}`}
          onDragOver={(e) => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)}
          onDrop={(e) => { e.preventDefault(); setDrag(false); add(e.dataTransfer.files) }}>
          <input type="file" multiple accept=".pdf,.docx,.txt,.md" onChange={(e) => add(e.target.files)} disabled={busy} hidden />
          <b>Drop files here or click to choose</b>
          <small>PDF, DOCX, TXT or MD · up to {MAX_MB} MB in total · scanned PDFs without text cannot be read</small>
        </label>
        {files.length > 0 && (
          <ul className="files">
            {files.map((f, i) => (
              <li key={i}>{f.name} <small>{(f.size / 1024 / 1024).toFixed(1)} MB</small>
                {!busy && <button type="button" className="icon" aria-label={`Remove ${f.name}`} onClick={() => setFiles(files.filter((_, j) => j !== i))}><X /></button>}</li>
            ))}
          </ul>
        )}
        {busy && <div className="progress"><div /><small>Reading, splitting and indexing… this can take up to a minute.</small></div>}
        {error && <p className="form-error">{error}</p>}
        <div className="row">
          <button type="button" onClick={onClose} disabled={busy}>Cancel</button>
          <button type="submit" className="primary" disabled={busy}>{busy ? 'Indexing…' : 'Add collection'}</button>
        </div>
      </form>
    </div>
  )
}
