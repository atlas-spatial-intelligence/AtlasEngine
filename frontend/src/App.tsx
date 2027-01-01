import { lazy, Suspense } from 'react'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import UploadPage from './pages/UploadPage'
import { JobDetailPage, JobsPage } from './pages/JobsPage'
import './App.css'

const ViewerPage = lazy(() => import('./pages/ViewerPage'))

export default function App() {
  return (
    <BrowserRouter basename={import.meta.env.BASE_URL}>
      <Routes>
        <Route path="/" element={<UploadPage />} />
        <Route path="/jobs" element={<JobsPage />} />
        <Route path="/jobs/:id" element={<JobDetailPage />} />
        <Route path="/viewer/:id" element={
          <Suspense fallback={<p className="content">正在加载场景…</p>}>
            <ViewerPage />
          </Suspense>
        } />
        <Route path="/viewer" element={<Navigate to="/jobs" replace />} />
      </Routes>
    </BrowserRouter>
  )
}
