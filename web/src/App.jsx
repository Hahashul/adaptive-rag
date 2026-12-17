import { lazy, Suspense, useEffect, useState } from 'react'
import { BarChart3, BookOpen, Columns3, FileText, Landmark, Menu, MessageSquare, Plus, SquarePen, Trash2 } from 'lucide-react'
import { api } from './api.js'
import Chat from './Chat.jsx'
import Compare from './Compare.jsx'
import Scores from './Scores.jsx'
import Upload from './Upload.jsx'

const PdfPanel = lazy(() => import('./PdfPanel.jsx')) // pdf.js is big: load it on the first citation click

const newChat = () => ({ id: crypto.randomUUID(), title: 'New chat', messages: [] })
const saved = JSON.parse(localStorage.getItem('chats') || 'null')

export default function App() {
  const [collections, setCollections] = useState([])
  const [collection, setCollection] = useState('all')
  const [page, setPage] = useState('chat')
  const [chats, setChats] = useState(saved?.length ? saved : [newChat()])
  const [activeId, setActiveId] = useState(chats[0].id)
  const [settings, setSettings] = useState({ mode: 'auto', rerank: false })
  const [source, setSource] = useState(null) // passage open in the PDF panel
  const [menuOpen, setMenuOpen] = useState(false)
  const [uploading, setUploading] = useState(false)

  const refresh = () => api.collections().then(setCollections).catch(() => setCollections([]))
  useEffect(() => { refresh() }, [])
  useEffect(() => { localStorage.setItem('chats', JSON.stringify(chats.slice(0, 30))) }, [chats])

  const chat = chats.find((c) => c.id === activeId) || chats[0]
  const updateChat = (id, fn) => setChats((cs) => cs.map((c) => (c.id === id ? fn(c) : c)))
  const go = (p) => { setPage(p); setMenuOpen(false) }
  const startChat = () => {
    if (!chat.messages.length) return go('chat')
    const c = newChat()
    setChats((cs) => [c, ...cs])
    setActiveId(c.id)
    go('chat')
  }
  const remove = async (name) => {
    if (!confirm(`Delete the collection "${name}" and its files? This cannot be undone.`)) return
    try {
      await api.deleteCollection(name)
      if (collection === name) setCollection('all')
      refresh()
    } catch (e) { alert(e.message) }
  }

  return (
    <div className={`app ${source ? 'with-panel' : ''}`}>
      <header className="topbar">
        <button className="icon" aria-label="Open menu" onClick={() => setMenuOpen(true)}><Menu /></button>
        <span className="brand-small">Adaptive RAG</span>
        <button className="icon" aria-label="New chat" onClick={startChat}><SquarePen /></button>
      </header>
      {menuOpen && <div className="scrim" onClick={() => setMenuOpen(false)} />}

      <aside className={`sidebar ${menuOpen ? 'open' : ''}`}>
        <div className="brand">
          <span className="logo"><BookOpen /></span>
          <div><b>Adaptive RAG</b><small>Answers with the page they came from</small></div>
        </div>
        <button className="new-chat" onClick={startChat}><Plus />New chat</button>
        <nav>
          {[['chat', 'Chat', MessageSquare], ['compare', 'Compare', Columns3], ['scores', 'Scores', BarChart3]].map(([p, label, Icon]) => (
            <button key={p} className={page === p ? 'active' : ''} onClick={() => go(p)}><Icon />{label}</button>
          ))}
        </nav>

        <section>
          <h4>Collection</h4>
          <select value={collection} onChange={(e) => setCollection(e.target.value)} aria-label="Collection">
            <option value="all">All documents</option>
            {collections.map((c) => <option key={c.name} value={c.name}>{c.name}</option>)}
          </select>
          <ul className="collections">
            {collections.map((c) => (
              <li key={c.name} className={collection === c.name ? 'active' : ''}>
                <button className="link" onClick={() => setCollection(c.name)} title={(c.files || []).join(', ')}>
                  {c.builtin ? <Landmark /> : <FileText />}<span>{c.name}</span>
                  <small>{c.chunks ? `${c.chunks} chunks` : 'built on first use'}</small>
                </button>
                {c.deletable && <button className="icon danger" aria-label={`Delete ${c.name}`} onClick={() => remove(c.name)}><Trash2 /></button>}
              </li>
            ))}
          </ul>
          <button className="ghost" onClick={() => setUploading(true)}><Plus />Add documents</button>
        </section>

        <section className="history">
          <h4>Chats</h4>
          {chats.map((c) => (
            <button key={c.id} className={`chat-item ${c.id === chat.id && page === 'chat' ? 'active' : ''}`}
              onClick={() => { setActiveId(c.id); go('chat') }}>{c.title}</button>
          ))}
        </section>

        <section className="settings">
          <h4>Settings</h4>
          <label>Search method
            <select value={settings.mode} onChange={(e) => setSettings({ ...settings, mode: e.target.value })}>
              <option value="auto">Auto (adaptive)</option>
              <option value="vector">Vector</option>
              <option value="keyword">Keyword</option>
              <option value="hybrid">Hybrid</option>
            </select>
          </label>
          <label className="toggle">
            <input type="checkbox" checked={settings.rerank} onChange={(e) => setSettings({ ...settings, rerank: e.target.checked })} />
            Rerank passages
          </label>
        </section>
      </aside>

      <main>
        {page === 'chat' && (
          <Chat key={chat.id} chat={chat} collection={collection} collections={collections} settings={settings}
            update={(fn) => updateChat(chat.id, fn)} openSource={setSource} />
        )}
        {page === 'compare' && <Compare collection={collection} settings={settings} openSource={setSource} />}
        {page === 'scores' && <Scores collection={collection} collections={collections} />}
      </main>

      {source && <Suspense fallback={<aside className="panel" />}><PdfPanel source={source} onClose={() => setSource(null)} /></Suspense>}
      {uploading && <Upload onClose={() => setUploading(false)} onDone={(name) => { setUploading(false); refresh(); setCollection(name) }} />}
    </div>
  )
}
