import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      '/chat': 'http://localhost:8000',
      '/health': 'http://localhost:8000',
      '/memories': 'http://localhost:8000',
      '/tree': 'http://localhost:8000',
      '/trace': 'http://localhost:8000',
      '/prune': 'http://localhost:8000',
    },
  },
})
