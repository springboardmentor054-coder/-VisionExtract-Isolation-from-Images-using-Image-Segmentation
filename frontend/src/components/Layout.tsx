import React, { useState } from 'react';
import { NavLink } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  Activity,
  Bot,
  CheckSquare,
  Download,
  Film,
  KeyRound,
  LayoutDashboard,
  Menu,
  Package,
  ShieldAlert,
  ShieldCheck,
  UploadCloud,
  X,
} from 'lucide-react';
import { apiClient } from '../api/client';
import { useReviewerSession } from '../context/ReviewerSessionContext';

const NAV_ITEMS = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard, end: true },
  { to: '/upload', label: 'Upload Video', icon: UploadCloud },
  { to: '/jobs', label: 'Processing Jobs', icon: Film },
  { to: '/catalog', label: 'Product Catalog', icon: Package },
  { to: '/review', label: 'Review Workbench', icon: CheckSquare },
  { to: '/agent', label: 'Agent Activity', icon: Bot },
  { to: '/exports', label: 'Exports', icon: Download },
];

export const Layout: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [mobileOpen, setMobileOpen] = useState(false);
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);
  const [authBusy, setAuthBusy] = useState(false);
  const { operatorLabel, setOperatorLabel, reviewerToken, setReviewerToken } = useReviewerSession();

  const healthQuery = useQuery({
    queryKey: ['system-health'],
    queryFn: apiClient.getSystemHealth,
    refetchInterval: 15000,
    retry: 1,
  });

  const authStatusQuery = useQuery({
    queryKey: ['auth-status'],
    queryFn: apiClient.getAuthStatus,
    refetchInterval: 30000,
    retry: 1,
  });

  const health = healthQuery.data;
  const authStatus = authStatusQuery.data;

  const handleExchangeCookieSession = async () => {
    setAuthError(null);
    setAuthBusy(true);
    try {
      await apiClient.loginSession(reviewerToken, operatorLabel);
      setReviewerToken('');
      await authStatusQuery.refetch();
      setAuthModalOpen(false);
    } catch (err) {
      setAuthError((err as Error).message || 'Authentication failed');
    } finally {
      setAuthBusy(false);
    }
  };

  const handleSignOut = async () => {
    setAuthBusy(true);
    try {
      await apiClient.logoutSession();
      setReviewerToken('');
      await authStatusQuery.refetch();
    } finally {
      setAuthBusy(false);
    }
  };

  return (
    <div className="min-h-screen flex bg-[#070B14] text-slate-100">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:w-64 lg:flex-col lg:fixed lg:inset-y-0 border-r border-slate-800/80 bg-[#0D1322]">
        <div className="px-5 py-5 border-b border-slate-800/80">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-blue-500 to-violet-600 flex items-center justify-center shadow-lg shadow-blue-500/20">
              <Activity className="w-4 h-4 text-white" />
            </div>
            <div>
              <div className="text-base font-bold tracking-tight text-white">VisionExtract</div>
              <div className="text-[11px] text-slate-400">Record Once. Build a Product Catalog.</div>
            </div>
          </div>
        </div>

        <nav className="flex-1 px-3 py-4 space-y-1" aria-label="Main navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.end}
                className={({ isActive }) =>
                  `flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-colors ${
                    isActive
                      ? 'bg-blue-500/15 text-blue-300 border border-blue-500/25'
                      : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/60 border border-transparent'
                  }`
                }
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span>{item.label}</span>
              </NavLink>
            );
          })}
        </nav>

        <div className="p-4 border-t border-slate-800/80 space-y-2.5 text-xs">
          <div className="flex items-center justify-between">
            <span className="text-slate-400">Backend Status</span>
            {healthQuery.isError ? (
              <span className="text-rose-400 font-medium">Offline</span>
            ) : health ? (
              <span className="inline-flex items-center gap-1.5 text-emerald-400 font-medium">
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
                Connected
              </span>
            ) : (
              <span className="text-slate-400">Checking...</span>
            )}
          </div>
          {health && (
            <>
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-slate-500">Compute</span>
                <span className="text-slate-300 font-mono truncate max-w-[130px]" title={health.gpu_name || 'CPU'}>
                  {health.cuda_available ? 'CUDA GPU' : 'CPU Mode'}
                </span>
              </div>
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-slate-500">Worker</span>
                <span className="text-slate-300 font-mono">
                  {health.worker_running ? 'Active' : 'Idle'}
                </span>
              </div>
            </>
          )}
        </div>
      </aside>

      {/* Mobile Navigation Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-black/70 backdrop-blur-sm"
            onClick={() => setMobileOpen(false)}
          />
          <aside className="relative w-64 max-w-[80vw] bg-[#0D1322] border-r border-slate-800 flex flex-col z-10">
            <div className="px-5 py-4 border-b border-slate-800 flex items-center justify-between">
              <div>
                <div className="text-base font-bold text-white">VisionExtract</div>
                <div className="text-[11px] text-slate-400">Record Once. Build a Product Catalog.</div>
              </div>
              <button
                type="button"
                aria-label="Close navigation menu"
                onClick={() => setMobileOpen(false)}
                className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <nav className="flex-1 px-3 py-4 space-y-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                return (
                  <NavLink
                    key={item.to}
                    to={item.to}
                    end={item.end}
                    onClick={() => setMobileOpen(false)}
                    className={({ isActive }) =>
                      `flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium ${
                        isActive
                          ? 'bg-blue-500/15 text-blue-300 border border-blue-500/25'
                          : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/60'
                      }`
                    }
                  >
                    <Icon className="w-4 h-4 shrink-0" />
                    <span>{item.label}</span>
                  </NavLink>
                );
              })}
            </nav>
          </aside>
        </div>
      )}

      {/* Main Content Column */}
      <div className="flex-1 lg:pl-64 flex flex-col min-w-0">
        <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-[#070B14]/90 backdrop-blur-md">
          <div className="px-4 sm:px-6 h-14 flex items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <button
                type="button"
                aria-label="Open navigation menu"
                onClick={() => setMobileOpen(true)}
                className="lg:hidden p-2 rounded-lg text-slate-300 hover:bg-slate-800"
              >
                <Menu className="w-5 h-5" />
              </button>
              <span className="lg:hidden text-sm font-bold text-white">VisionExtract</span>
              <span className="hidden sm:inline-flex items-center gap-1.5 text-xs text-slate-400">
                <span className="font-mono text-slate-300">{health?.version || 'v2.0'}</span>
                <span>·</span>
                <span>Detector: {health?.detector_mode || 'coco_seg'}</span>
              </span>
            </div>

            <button
              type="button"
              onClick={() => setAuthModalOpen(true)}
              className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg border border-slate-800 bg-[#0D1322] hover:bg-slate-800/70 text-xs transition-colors"
            >
              {health?.review_auth_enforced ? (
                <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" />
              ) : (
                <ShieldAlert className="w-3.5 h-3.5 text-amber-400" />
              )}
              <span className="text-slate-300 font-medium">{operatorLabel}</span>
              <span className="hidden md:inline text-[11px] text-slate-500">
                {health?.review_auth_enforced
                  ? authStatus?.authenticated || reviewerToken
                    ? '(Authenticated)'
                    : '(Sign In Required)'
                  : '(Unauthenticated Label)'}
              </span>
            </button>
          </div>
        </header>

        <main className="flex-1 px-4 sm:px-6 py-6 max-w-[1440px] w-full mx-auto">
          {children}
        </main>
      </div>

      {/* Operator Session / Security Disclosure Modal */}
      {authModalOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/70 backdrop-blur-sm">
          <div className="w-full max-w-md rounded-2xl border border-slate-800 bg-[#0D1322] p-6 shadow-2xl space-y-4">
            <div className="flex items-start justify-between">
              <div className="flex items-center gap-2">
                <KeyRound className="w-5 h-5 text-blue-400" />
                <h2 className="text-base font-semibold text-white">Operator Audit Session</h2>
              </div>
              <button
                type="button"
                aria-label="Close modal"
                onClick={() => setAuthModalOpen(false)}
                className="p-1 text-slate-400 hover:text-white"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-200 space-y-1">
              <div className="font-semibold text-amber-100">Authentication Disclosure</div>
              <p>
                {health?.review_auth_enforced
                  ? 'Backend token enforcement is ACTIVE (X-Reviewer-Token required for review mutations).'
                  : 'Local development mode: operator names below are unverified audit trail labels, not authenticated identities. Set VISIONEXTRACT_REVIEW_API_TOKEN before any network-exposed deployment.'}
              </p>
            </div>

            <div className="space-y-3">
              <div>
                <label htmlFor="operator-label-input" className="block text-xs font-medium text-slate-300 mb-1">
                  Operator Audit Label (Recorded in Correction History)
                </label>
                <input
                  id="operator-label-input"
                  type="text"
                  value={operatorLabel}
                  onChange={(e) => setOperatorLabel(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
                />
              </div>

              <div>
                <label htmlFor="reviewer-token-input" className="block text-xs font-medium text-slate-300 mb-1">
                  Operator API Token (Exchanged for HttpOnly Session Cookie)
                </label>
                <input
                  id="reviewer-token-input"
                  type="password"
                  value={reviewerToken}
                  placeholder="Enter server VISIONEXTRACT_API_AUTH_TOKEN"
                  onChange={(e) => setReviewerToken(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
                />
              </div>
              {authError && (
                <div className="text-xs text-rose-300 bg-rose-500/10 border border-rose-500/30 rounded-lg px-3 py-2">
                  {authError}
                </div>
              )}
            </div>

            <div className="flex items-center justify-between gap-2 pt-2">
              {authStatus?.authenticated ? (
                <button
                  type="button"
                  disabled={authBusy}
                  onClick={handleSignOut}
                  className="px-3 py-2 rounded-lg border border-rose-500/40 text-xs font-medium text-rose-200 hover:bg-rose-500/10"
                >
                  Sign Out
                </button>
              ) : (
                <span />
              )}
              <div className="flex items-center gap-2">
                {health?.review_auth_enforced && (
                  <button
                    type="button"
                    disabled={authBusy || !reviewerToken.trim()}
                    onClick={handleExchangeCookieSession}
                    className="px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-xs font-semibold text-white transition-colors"
                  >
                    Sign In
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => setAuthModalOpen(false)}
                  className="px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-xs font-semibold text-white transition-colors"
                >
                  Done
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
