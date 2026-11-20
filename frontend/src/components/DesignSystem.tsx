import React, { useEffect, useState } from 'react';
import { AlertTriangle, X } from 'lucide-react';

export const PageHeader: React.FC<{
  title: string;
  subtitle: string;
  badge?: string;
  actions?: React.ReactNode;
}> = ({ title, subtitle, badge, actions }) => (
  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
    <div className="space-y-1">
      <div className="flex flex-wrap items-center gap-2.5">
        <h1 className="text-2xl font-bold tracking-tight text-white">{title}</h1>
        {badge && (
          <span className="px-2 py-0.5 rounded-full text-[11px] font-medium bg-blue-500/15 text-blue-300 border border-blue-500/30">
            {badge}
          </span>
        )}
      </div>
      <p className="text-sm text-slate-400 max-w-2xl">{subtitle}</p>
    </div>
    {actions && <div className="flex flex-wrap items-center gap-2.5 shrink-0">{actions}</div>}
  </div>
);

function useAnimatedValue(target: number | null | undefined): string {
  const [displayed, setDisplayed] = useState<number | null>(
    typeof target === 'number' ? target : null
  );

  useEffect(() => {
    if (typeof target !== 'number' || !Number.isFinite(target)) {
      setDisplayed(null);
      return;
    }
    const reducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reducedMotion || displayed === null) {
      setDisplayed(target);
      return;
    }
    const startVal = displayed;
    if (startVal === target) return;
    const duration = 280;
    const t0 = performance.now();
    let rafId = 0;

    const tick = (now: number) => {
      const elapsed = Math.min(1, (now - t0) / duration);
      const eased = 1 - Math.pow(1 - elapsed, 3);
      setDisplayed(Math.round(startVal + (target - startVal) * eased));
      if (elapsed < 1) {
        rafId = requestAnimationFrame(tick);
      }
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [target]); // eslint-disable-line react-hooks/exhaustive-deps

  return displayed === null ? '—' : String(displayed);
}

export const MetricCard: React.FC<{
  label: string;
  value: number | null | undefined;
  icon: React.ReactNode;
  footer?: React.ReactNode;
  accentClass?: string;
}> = ({ label, value, icon, footer, accentClass = 'border-slate-800/90' }) => {
  const textVal = useAnimatedValue(value);

  return (
    <div className={`glass-panel rounded-xl p-5 border ${accentClass}`}>
      <div className="flex items-center justify-between text-xs text-slate-400">
        <span>{label}</span>
        {icon}
      </div>
      <div className="mt-2.5 text-2xl font-bold text-white tabular-nums">{textVal}</div>
      {footer && <div className="mt-2 text-xs text-slate-400">{footer}</div>}
    </div>
  );
};

export const SkeletonCard: React.FC<{ heightClass?: string }> = ({ heightClass = 'h-32' }) => (
  <div className={`rounded-xl border border-slate-800 bg-slate-900/60 animate-pulse ${heightClass}`} />
);

export const ProgressBar: React.FC<{
  percent: number;
  status?: 'PENDING' | 'VALIDATING' | 'PROCESSING' | 'COMPLETED' | 'FAILED' | 'CANCELLED';
  label?: string;
}> = ({ percent, status = 'PROCESSING', label }) => {
  const clamped = Math.min(100, Math.max(0, Math.round(percent)));
  const barColor =
    status === 'FAILED'
      ? 'bg-rose-500'
      : status === 'CANCELLED'
      ? 'bg-zinc-500'
      : status === 'COMPLETED'
      ? 'bg-emerald-500'
      : 'bg-gradient-to-r from-blue-500 to-violet-500';

  return (
    <div className="space-y-1.5">
      {label && (
        <div className="flex items-center justify-between text-xs">
          <span className="text-slate-300">{label}</span>
          <span className="font-mono text-slate-200 tabular-nums">{clamped}%</span>
        </div>
      )}
      <div
        role="progressbar"
        aria-valuenow={clamped}
        aria-valuemin={0}
        aria-valuemax={100}
        className="h-2 w-full rounded-full bg-slate-800/90 overflow-hidden"
      >
        <div className={`h-full rounded-full transition-all duration-300 ${barColor}`} style={{ width: `${clamped}%` }} />
      </div>
    </div>
  );
};

export const ConfirmDialog: React.FC<{
  open: boolean;
  title: string;
  description: string;
  confirmLabel: string;
  tone?: 'danger' | 'primary';
  busy?: boolean;
  onCancel: () => void;
  onConfirm: () => void;
}> = ({
  open,
  title,
  description,
  confirmLabel,
  tone = 'danger',
  busy = false,
  onCancel,
  onConfirm,
}) => {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onCancel();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onCancel]);

  if (!open) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="confirm-dialog-title"
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/75 backdrop-blur-sm"
    >
      <div className="glass-panel w-full max-w-md rounded-2xl p-6 space-y-4">
        <div className="flex items-start justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <AlertTriangle
              className={`w-5 h-5 shrink-0 ${tone === 'danger' ? 'text-rose-400' : 'text-blue-400'}`}
            />
            <h2 id="confirm-dialog-title" className="text-base font-semibold text-white">
              {title}
            </h2>
          </div>
          <button
            type="button"
            aria-label="Close confirmation dialog"
            onClick={onCancel}
            className="p-1 rounded text-slate-400 hover:text-white"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
        <p className="text-xs text-slate-300 leading-relaxed">{description}</p>
        <div className="flex items-center justify-end gap-2.5 pt-2">
          <button
            type="button"
            onClick={onCancel}
            className="px-3.5 py-2 rounded-lg border border-slate-700 text-xs font-medium text-slate-300 hover:bg-slate-800"
          >
            Cancel
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={onConfirm}
            className={`px-4 py-2 rounded-lg text-xs font-semibold text-white disabled:opacity-50 ${
              tone === 'danger'
                ? 'bg-rose-600 hover:bg-rose-500'
                : 'bg-blue-600 hover:bg-blue-500'
            }`}
          >
            {busy ? 'Processing...' : confirmLabel}
          </button>
        </div>
      </div>
    </div>
  );
};
