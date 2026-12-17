// Every call goes to our own server; the model key never reaches the browser.
async function call(path, options = {}) {
  const r = await fetch(path, options)
  const body = await r.json().catch(() => ({}))
  if (!r.ok) throw new Error(typeof body.detail === 'string' ? body.detail : `Request failed (${r.status})`)
  return body
}
const post = (path, data) => call(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) })

export const api = {
  collections: () => call('/api/collections'),
  suggestions: (collection) => call(`/api/suggestions?collection=${encodeURIComponent(collection)}`),
  addCollection: (name, files) => {
    const form = new FormData()
    form.append('name', name)
    files.forEach((f) => form.append('files', f))
    return call('/api/collections', { method: 'POST', body: form })
  },
  deleteCollection: (name) => call(`/api/collections/${encodeURIComponent(name)}`, { method: 'DELETE' }),
  ask: (data) => post('/api/ask', data),
  compare: (data) => post('/api/compare', data),
  scores: () => call('/api/scores'),
  feedback: (data) => post('/api/feedback', data),
  fileUrl: (collection, name) => `/api/file?collection=${encodeURIComponent(collection)}&name=${encodeURIComponent(name)}`,
}
