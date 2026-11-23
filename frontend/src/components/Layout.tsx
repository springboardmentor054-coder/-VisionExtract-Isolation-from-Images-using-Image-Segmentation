import React, { useState } from 'react';
import { Link, NavLink } from 'react-router-dom';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Bot,
  CheckSquare,
  Compass,
  Download,
  Film,
  KeyRound,
  LayoutDashboard,
  Menu,
  Package,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  UploadCloud,
  X,
} from 'lucide-react';
import { apiClient } from '../api/client';
import { isDemoMode, resetDemoState } from '../api/demoProvider';
import { useToast } from './ToastContext';
import { useReviewerSession } from '../context/ReviewerSessionContext';

export const Layout: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const demo = isDemoMode();
  const queryClient = useQueryClient();
  const { pushToast } = useToast();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);
  const [authBusy, setAuthBusy] = useState(false);
  const { operatorLabel, setOperatorLabel, reviewerToken, setReviewerToken } = useReviewerSession();

  const navItems = [
    { to: demo ? '/' : '/overview', label: 'Overview', icon: Compass, end: true },
    { to: demo ? '/dashboard' : '/', label: 'Dashboard', icon: LayoutDashboard, end: true },
    { to: '/jobs', label: 'Analysis', icon: Film },
    { to: '/catalog', label: 'Catalog', icon: Package },
    { to: '/review', label: 'Review', icon: CheckSquare },
    { to: '/agent', label: 'Agent', icon: Bot },
    { to: '/upload', label: 'Upload', icon: UploadCloud },
    { to: '/exports', label: 'Exports', icon: Download },
  ];

  const healthQuery = useQuery({
    queryKey: ['system-health'],
    queryFn: apiClient.getSystemHealth,
    refetchInterval: demo ? false : 15000,
    retry: demo ? 0 : 1,
  });

  const authStatusQuery = useQuery({
    queryKey: ['auth-status'],
    queryFn: apiClient.getAuthStatus,
    refetchInterval: demo ? false : 30000,
    retry: demo ? 0 : 1,
  });

  const health = healthQuery.data;
  const authStatus = authStatusQuery.data;

  const handleResetDemo = () => {
    resetDemoState();
    queryClient.invalidateQueries();
    pushToast({
      title: 'Demo session reset',
      description: 'Restored original recorded five-video evaluation dataset.',
      tone: 'info',
    });
  };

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
    <div className="min-h-screen flex flex-col bg-[#09090B] text-[#FAFAFA]">
      {/* Top Architectural Command Rail */}
      <header className="sticky top-0 z-40 border-b border-[#222228] bg-[#09090B]/95 backdrop-blur-md">
        <div className="max-w-[1600px] mx-auto px-4 sm:px-6 h-14 flex items-center justify-between gap-4">
          {/* Brand Wordmark */}
          <div className="flex items-center gap-3 shrink-0">
            <button
              type="button"
              aria-label="Open navigation menu"
              onClick={() => setMobileOpen(true)}
              className="lg:hidden p-1.5 rounded border border-[#222228] text-[#A1A1AA] hover:text-white"
            >
              <Menu className="w-4 h-4" />
            </button>

            <Link to="/" className="flex items-center gap-2.5 group">
              <span className="w-6 h-6 rounded-sm border border-[#D4FF00]/60 bg-[#111114] flex items-center justify-center">
                <span className="w-2 h-2 bg-[#D4FF00]" />
              </span>
              <div className="leading-none">
                <span className="font-display text-sm font-bold tracking-[0.08em] text-[#FAFAFA] group-hover:text-[#D4FF00] transition-colors">
                  VISIONEXTRACT
                </span>
                <span className="hidden sm:inline-block ml-2 font-mono text-[10px] uppercase tracking-widest text-[#71717A]">
                  VISUAL INTELLIGENCE OS
                </span>
              </div>
            </Link>
          </div>

          {/* Center Navigation Rail (Desktop) */}
          <nav className="hidden lg:flex items-center gap-1" aria-label="Main navigation">
            {navItems.map((item) => {
              const Icon = item.icon;
              return (
                <NavLink
                  key={item.to}
                  to={item.to}
                  end={item.end}
                  className={({ isActive }) =>
                    `inline-flex items-center gap-1.5 px-3 py-1.5 rounded-sm font-mono text-[11px] uppercase tracking-wider transition-colors border ${
                      isActive
                        ? 'bg-[#D4FF00]/12 text-[#D4FF00] border-[#D4FF00]/40'
                        : 'text-[#A1A1AA] border-transparent hover:text-[#FAFAFA] hover:bg-[#16161B]'
                    }`
                  }
                >
                  <Icon className="w-3.5 h-3.5 shrink-0" />
                  <span>{item.label}</span>
                </NavLink>
              );
            })}
          </nav>

          {/* Right Status / Demo Controls */}
          <div className="flex items-center gap-2 shrink-0">
            {demo ? (
              <>
                <span className="hidden md:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-sm border border-[#D4FF00]/35 bg-[#D4FF00]/10 font-mono text-[10px] uppercase tracking-wider text-[#D4FF00]">
                  <span className="w-1.5 h-1.5 rounded-full bg-[#D4FF00]" />
                  Interactive Demo
                </span>
                <button
                  type="button"
                  onClick={handleResetDemo}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-sm border border-[#2A2A32] bg-[#111114] hover:border-[#D4FF00]/50 hover:text-[#D4FF00] font-mono text-[11px] text-[#FAFAFA] transition-colors"
                >
                  <RotateCcw className="w-3 h-3" />
                  <span>Reset Demo</span>
                </button>
              </>
            ) : (
              <>
                <span className="hidden xl:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-sm border border-[#222228] bg-[#111114] font-mono text-[10px] text-[#A1A1AA]">
                  <span
                    className={`w-1.5 h-1.5 rounded-full ${
                      healthQuery.isError
                        ? 'bg-rose-500'
                        : health
                        ? 'bg-emerald-400'
                        : 'bg-zinc-500'
                    }`}
                  />
                  {healthQuery.isError
                    ? 'Backend Offline'
                    : health
                    ? health.cuda_available
                      ? 'CUDA GPU'
                      : 'CPU Mode'
                    : 'Checking...'}
                </span>

                <button
                  type="button"
                  onClick={() => setAuthModalOpen(true)}
                  className="inline-flex items-center gap-2 px-2.5 py-1.5 rounded-sm border border-[#222228] bg-[#111114] hover:border-[#383842] text-xs transition-colors"
                >
                  {health?.review_auth_enforced ? (
                    <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" />
                  ) : (
                    <ShieldAlert className="w-3.5 h-3.5 text-amber-400" />
                  )}
                  <span className="font-mono text-[11px] text-[#FAFAFA]">{operatorLabel}</span>
                </button>
              </>
            )}
          </div>
        </div>

        {/* Subtle Demo Disclosure Ribbon */}
        {demo && (
          <div className="border-t border-[#222228] bg-[#111114]/90">
            <div className="max-w-[1600px] mx-auto px-4 sm:px-6 py-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px]">
              <div className="flex flex-wrap items-center gap-2 text-[#A1A1AA]">
                <span className="font-mono font-semibold text-[#FAFAFA]">
                  VisionExtract V4 — Interactive Demo
                </span>
                <span className="text-[#3F3F46]">|</span>
                <span>
                  Replaying real recorded AI pipeline outputs (YOLO11 + SAM 2.1 + EasyOCR + Agent) from 5 evaluation videos. Edits stay local to your browser.
                </span>
              </div>
              <Link
                to="/jobs/1"
                className="font-mono text-[10px] uppercase tracking-wider text-[#D4FF00] hover:underline shrink-0"
              >
                Open 3-Panel Analysis →
              </Link>
            </div>
          </div>
        )}
      </header>

      {/* Mobile Navigation Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-black/80 backdrop-blur-sm"
            onClick={() => setMobileOpen(false)}
          />
          <aside className="relative w-72 max-w-[85vw] bg-[#111114] border-r border-[#222228] flex flex-col z-10">
            <div className="px-5 py-4 border-b border-[#222228] flex items-center justify-between">
              <div>
                <div className="font-display text-sm font-bold tracking-[0.08em] text-white">
                  VISIONEXTRACT
                </div>
                <div className="font-mono text-[10px] text-[#71717A] uppercase">
                  {demo ? 'V4 — Interactive Demo' : 'Visual Intelligence OS'}
                </div>
              </div>
              <button
                type="button"
                aria-label="Close navigation menu"
                onClick={() => setMobileOpen(false)}
                className="p-1.5 rounded text-[#A1A1AA] hover:text-white"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <nav className="flex-1 px-3 py-4 space-y-1">
              {navItems.map((item) => {
                const Icon = item.icon;
                return (
                  <NavLink
                    key={item.to}
                    to={item.to}
                    end={item.end}
                    onClick={() => setMobileOpen(false)}
                    className={({ isActive }) =>
                      `flex items-center gap-3 px-3 py-2.5 rounded-sm font-mono text-xs uppercase tracking-wider border ${
                        isActive
                          ? 'bg-[#D4FF00]/12 text-[#D4FF00] border-[#D4FF00]/35'
                          : 'text-[#A1A1AA] border-transparent hover:text-white hover:bg-[#18181D]'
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

      {/* Main Content Stage */}
      <main className="flex-1 px-4 sm:px-6 py-6 max-w-[1600px] w-full mx-auto ve-stage-enter">
        {children}
      </main>

      {/* Operator Session / Security Disclosure Modal (Live Mode) */}
      {authModalOpen && !demo && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-sm">
          <div className="w-full max-w-md rounded-xl border border-[#222228] bg-[#111114] p-6 shadow-2xl space-y-4">
            <div className="flex items-start justify-between">
              <div className="flex items-center gap-2">
                <KeyRound className="w-5 h-5 text-[#D4FF00]" />
                <h2 className="font-display text-base font-semibold text-white">
                  Operator Audit Session
                </h2>
              </div>
              <button
                type="button"
                aria-label="Close modal"
                onClick={() => setAuthModalOpen(false)}
                className="p-1 text-[#A1A1AA] hover:text-white"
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
                <label
                  htmlFor="operator-label-input"
                  className="block text-xs font-medium text-[#A1A1AA] mb-1"
                >
                  Operator Audit Label (Recorded in Correction History)
                </label>
                <input
                  id="operator-label-input"
                  type="text"
                  value={operatorLabel}
                  onChange={(e) => setOperatorLabel(e.target.value)}
                  className="w-full rounded-md border border-[#2A2A32] bg-[#09090B] px-3 py-2 text-sm text-white focus:outline-none focus:border-[#D4FF00]"
                />
              </div>

              <div>
                <label
                  htmlFor="reviewer-token-input"
                  className="block text-xs font-medium text-[#A1A1AA] mb-1"
                >
                  Operator API Token (Exchanged for HttpOnly Session Cookie)
                </label>
                <input
                  id="reviewer-token-input"
                  type="password"
                  value={reviewerToken}
                  placeholder="Enter server VISIONEXTRACT_API_AUTH_TOKEN"
                  onChange={(e) => setReviewerToken(e.target.value)}
                  className="w-full rounded-md border border-[#2A2A32] bg-[#09090B] px-3 py-2 text-sm text-white focus:outline-none focus:border-[#D4FF00]"
                />
              </div>
              {authError && (
                <div className="text-xs text-rose-300 bg-rose-500/10 border border-rose-500/30 rounded-md px-3 py-2">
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
                  className="px-3 py-2 rounded-md border border-rose-500/40 text-xs font-medium text-rose-200 hover:bg-rose-500/10"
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
                    className="px-4 py-2 rounded-md bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-xs font-semibold text-white transition-colors"
                  >
                    Sign In
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => setAuthModalOpen(false)}
                  className="signal-btn px-4 py-2 rounded-md text-xs"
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
