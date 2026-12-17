import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Dev: the API runs on 127.0.0.1:8600 (python -m server.api); production: the API serves web/dist itself.
export default defineConfig({
  plugins: [react()],
  server: { host: '127.0.0.1', port: 5173, proxy: { '/api': 'http://127.0.0.1:8600' } },
})
