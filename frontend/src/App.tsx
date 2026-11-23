import React, { Suspense, lazy } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { isDemoMode } from './api/demoProvider';
import { Layout } from './components/Layout';
import { ToastProvider } from './components/ToastContext';
import { ReviewerSessionProvider } from './context/ReviewerSessionContext';

const LandingPage = lazy(() =>
  import('./pages/LandingPage').then((m) => ({ default: m.LandingPage }))
);
const DashboardPage = lazy(() =>
  import('./pages/DashboardPage').then((m) => ({ default: m.DashboardPage }))
);
const UploadPage = lazy(() =>
  import('./pages/UploadPage').then((m) => ({ default: m.UploadPage }))
);
const JobsPage = lazy(() =>
  import('./pages/JobsPage').then((m) => ({ default: m.JobsPage }))
);
const JobIntelligencePage = lazy(() =>
  import('./pages/JobIntelligencePage').then((m) => ({ default: m.JobIntelligencePage }))
);
const CatalogPage = lazy(() =>
  import('./pages/CatalogPage').then((m) => ({ default: m.CatalogPage }))
);
const ProductDetailPage = lazy(() =>
  import('./pages/ProductDetailPage').then((m) => ({ default: m.ProductDetailPage }))
);
const ReviewWorkbenchPage = lazy(() =>
  import('./pages/ReviewWorkbenchPage').then((m) => ({ default: m.ReviewWorkbenchPage }))
);
const AgentActivityPage = lazy(() =>
  import('./pages/AgentActivityPage').then((m) => ({ default: m.AgentActivityPage }))
);
const ExportsPage = lazy(() =>
  import('./pages/ExportsPage').then((m) => ({ default: m.ExportsPage }))
);

export function createAppQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        staleTime: 3000,
        retry: 1,
        refetchOnWindowFocus: false,
      },
    },
  });
}

const defaultQueryClient = createAppQueryClient();

export const AppRoutes: React.FC = () => {
  const demo = isDemoMode();
  return (
    <Layout>
      <Suspense
        fallback={
          <div className="py-16 text-center font-mono text-xs uppercase tracking-widest text-[#71717A]">
            Initializing VisionExtract module...
          </div>
        }
      >
        <Routes>
          <Route path="/" element={demo ? <LandingPage /> : <DashboardPage />} />
          <Route path="/overview" element={<LandingPage />} />
          <Route path="/dashboard" element={<DashboardPage />} />
          <Route path="/upload" element={<UploadPage />} />
          <Route path="/jobs" element={<JobsPage />} />
          <Route path="/jobs/:jobId" element={<JobIntelligencePage />} />
          <Route path="/catalog" element={<CatalogPage />} />
          <Route path="/products/:productId" element={<ProductDetailPage />} />
          <Route path="/review" element={<ReviewWorkbenchPage />} />
          <Route path="/agent" element={<AgentActivityPage />} />
          <Route path="/exports" element={<ExportsPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </Suspense>
    </Layout>
  );
};

export const App: React.FC<{ queryClient?: QueryClient }> = ({
  queryClient = defaultQueryClient,
}) => (
  <QueryClientProvider client={queryClient}>
    <ToastProvider>
      <ReviewerSessionProvider>
        <BrowserRouter>
          <AppRoutes />
        </BrowserRouter>
      </ReviewerSessionProvider>
    </ToastProvider>
  </QueryClientProvider>
);

export default App;
