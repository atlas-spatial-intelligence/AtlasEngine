import { existsSync } from 'node:fs'
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// 大文件（数 GB）经代理上传时，默认超时会变成 "Request Timeout"
const LONG_TIMEOUT_MS = 0 // 0 = 不限制

export default defineConfig({
  base: process.env.SCANNER_PUBLIC_BASE || '/',
  plugins: [react()],
  define: {
    'import.meta.env.VITE_SCANNER_EDITOR': JSON.stringify(
      process.env.VITE_SCANNER_EDITOR ?? String(existsSync('public/editor/index.html')),
    ),
  },
  server: {
    port: Number(process.env.SCANNER_FRONTEND_PORT || 5174),
    strictPort: true,
    proxy: {
      '/api': {
        target: `http://127.0.0.1:${process.env.SCANNER_BACKEND_PORT || 8001}`,
        changeOrigin: true,
        timeout: LONG_TIMEOUT_MS,
        proxyTimeout: LONG_TIMEOUT_MS,
      },
    },
  },
})
