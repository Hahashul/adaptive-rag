import { useEffect, useRef, useState } from 'react'
import { getDocument, GlobalWorkerOptions, Util } from 'pdfjs-dist'
import workerUrl from 'pdfjs-dist/build/pdf.worker.min.mjs?url'
import { ChevronLeft, ChevronRight, X } from 'lucide-react'
import { api } from './api.js'

GlobalWorkerOptions.workerSrc = workerUrl
const docs = new Map() // url -> loading task promise, so reopening a citation is instant
const norm = (s) => s.toLowerCase().replace(/[^a-z0-9]/g, '')

// [start, end) of the passage inside the page text, both squeezed to letters and digits (PDF spacing differs from ours).
export function locate(page, passage) {
  const target = norm(passage)
  if (!target) return null
  const exact = page.indexOf(target)
  if (exact >= 0) return [exact, exact + target.length]
  const find = (from, dir) => {
    for (let k = 0; k + 24 <= target.length; k += 24) {
      const piece = dir > 0 ? target.slice(k, k + 24) : target.slice(target.length - k - 24, target.length - k)
      const at = dir > 0 ? page.indexOf(piece, from) : page.lastIndexOf(piece)
      if (at >= 0) return dir > 0 ? Math.max(0, at - k) : at + 24 + k
    }
    return -1
  }
  if (target.length < 24) { const at = page.indexOf(target); return at < 0 ? null : [at, at + target.length] }
  const start = find(0, 1)
  if (start < 0) return null
  const end = find(start, -1)
  return [start, end > start ? end : page.length] // a passage that runs onto the next page is lit to the bottom
}

export default function PdfPanel({ source, onClose }) {
  const isPdf = /\.pdf$/i.test(source.file) && source.collection
  const [pageNo, setPageNo] = useState(source.page)
  const [pages, setPages] = useState(0)
  const [boxes, setBoxes] = useState([])
  const [error, setError] = useState('')
  const canvas = useRef(null)
  const wrap = useRef(null)
  const url = isPdf ? api.fileUrl(source.collection, source.file) : null

  useEffect(() => setPageNo(source.page), [source])
  useEffect(() => {
    if (!isPdf) return
    let cancelled = false
    setError('')
    if (!docs.has(url)) docs.set(url, getDocument({ url }).promise)
    docs.get(url).then(async (pdf) => {
      setPages(pdf.numPages)
      const page = await pdf.getPage(Math.min(Math.max(pageNo, 1), pdf.numPages))
      const width = wrap.current.clientWidth - 2
      const viewport = page.getViewport({ scale: width / page.getViewport({ scale: 1 }).width })
      const dpr = window.devicePixelRatio || 1
      const c = canvas.current
      c.width = viewport.width * dpr
      c.height = viewport.height * dpr
      c.style.width = `${viewport.width}px`
      c.style.height = `${viewport.height}px`
      await page.render({ canvas: c, canvasContext: c.getContext('2d'), viewport, transform: [dpr, 0, 0, dpr, 0, 0] }).promise
      if (cancelled) return
      const items = (await page.getTextContent()).items.filter((i) => i.str)
      let text = ''
      const spans = items.map((i) => { const a = text.length; text += norm(i.str); return [a, text.length] })
      const hit = pageNo === source.page ? locate(text, source.text) : null
      const lit = hit ? items.filter((_, n) => spans[n][1] > hit[0] && spans[n][0] < hit[1] && spans[n][1] > spans[n][0]) : []
      setBoxes(lit.map((i) => {
        const t = Util.transform(viewport.transform, i.transform)
        const h = Math.hypot(t[2], t[3])
        return { left: t[4], top: t[5] - h, width: i.width * viewport.scale, height: h * 1.15 }
      }))
    }).catch((e) => !cancelled && setError(e?.message?.includes('404') || e?.status === 404 ? 'The original file is not stored on the server.' : 'Could not open this PDF.'))
    return () => { cancelled = true }
  }, [url, pageNo, source])

  useEffect(() => {
    if (boxes.length) wrap.current?.querySelector('.hl')?.scrollIntoView({ block: 'center', behavior: 'smooth' })
  }, [boxes])

  return (
    <aside className="panel" aria-label="Source viewer">
      <header>
        <div>
          <b>{source.label}</b>
          <small>{source.file}{source.collection ? ` · ${source.collection}` : ''}</small>
        </div>
        <button className="icon" aria-label="Close source" onClick={onClose}><X /></button>
      </header>
      {isPdf ? (
        <>
          <div className="pager">
            <button aria-label="Previous page" disabled={pageNo <= 1} onClick={() => setPageNo(pageNo - 1)}><ChevronLeft /></button>
            <span>Page {pageNo}{pages ? ` of ${pages}` : ''}</span>
            <button aria-label="Next page" disabled={pages && pageNo >= pages} onClick={() => setPageNo(pageNo + 1)}><ChevronRight /></button>
            {pageNo !== source.page && <button className="link" onClick={() => setPageNo(source.page)}>Back to cited page</button>}
            <a href={`${url}#page=${pageNo}`} target="_blank" rel="noreferrer">Open PDF</a>
          </div>
          <div className="page" ref={wrap}>
            {error ? <div className="state error">{error}</div> : (
              <div className="sheet">
                <canvas ref={canvas} />
                {boxes.map((b, i) => <span key={i} className="hl" style={b} />)}
              </div>
            )}
          </div>
        </>
      ) : null}
      <div className="passage-box">
        <small>Cited passage</small>
        <p>{source.text || 'No passage text.'}</p>
      </div>
    </aside>
  )
}
