import React, { useEffect, useState } from 'react';
import { AlertTriangle, X } from 'lucide-react';

export const PageHeader: React.FC<{
  title: string;
  subtitle: string;
  badge?: string;
  eyebrow?: string;
  actions?: React.ReactNode;
}> = ({ title, subtitle, badge, eyebrow, actions }) => (
  <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 pb-5 border-b border-[#222228]">
    <div className="space-y-1.5">
      {eyebrow && (
        <div className="font-mono text-[10px] uppercase tracking-[0.2em] text-[#D4FF00]">
          {eyebrow}
        </div>
      )}
      <div className="flex flex-wrap items-center gap-3">
        <h1 className="font-display text-2xl sm:text-3xl font-semibold tracking-tight text-[#FAFAFA]">
          {title}
        </h1>
        {badge && (
          <span className="px-2.5 py-0.5 rounded-sm font-mono text-[11px] uppercase tracking-wider bg-[#D4FF00]/10 text-[#D4FF00] border border-[#D4FF00]/30">
            {badge}
          </span>
        )}
      </div>
      <p className="text-sm text-[#A1A1AA] max-w-2xl leading-relaxed">{subtitle}</p>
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
    const duration = 260;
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
}> = ({ label, value, icon, footer, accentClass = 'border-[#222228]' }) => {
  const textVal = useAnimatedValue(value);

  return (
    <div className={`obsidian-panel rounded-lg p-4 border ${accentClass}`}>
      <div className="flex items-center justify-between font-mono text-[11px] uppercase tracking-wider text-[#A1A1AA]">
        <span>{label}</span>
        {icon}
      </div>
      <div className="mt-2 font-display text-2xl font-semibold text-[#FAFAFA] tabular-nums">
        {textVal}
      </div>
      {footer && <div className="mt-1.5 text-xs text-[#71717A]">{footer}</div>}
    </div>
  );
};

export const SkeletonCard: React.FC<{ heightClass?: string }> = ({ heightClass = 'h-32' }) => (
  <div className={`rounded-lg border border-[#222228] bg-[#111114] animate-pulse ${heightClass}`} />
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
      ? 'bg-emerald-400'
      : 'bg-[#D4FF00]';

  return (
    <div className="space-y-1.5">
      {label && (
        <div className="flex items-center justify-between text-xs">
          <span className="text-[#A1A1AA]">{label}</span>
          <span className="font-mono text-[#FAFAFA] tabular-nums">{clamped}%</span>
        </div>
      )}
      <div
        role="progressbar"
        aria-valuenow={clamped}
        aria-valuemin={0}
        aria-valuemax={100}
        className="h-1.5 w-full rounded-sm bg-[#222228] overflow-hidden"
      >
        <div
          className={`h-full transition-all duration-300 ${barColor}`}
          style={{ width: `${clamped}%` }}
        />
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
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-sm"
    >
      <div className="obsidian-panel w-full max-w-md rounded-xl p-6 space-y-4">
        <div className="flex items-start justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <AlertTriangle
              className={`w-5 h-5 shrink-0 ${tone === 'danger' ? 'text-rose-400' : 'text-[#D4FF00]'}`}
            />
            <h2 id="confirm-dialog-title" className="font-display text-base font-semibold text-white">
              {title}
            </h2>
          </div>
          <button
            type="button"
            aria-label="Close confirmation dialog"
            onClick={onCancel}
            className="p-1 rounded text-[#A1A1AA] hover:text-white"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
        <p className="text-xs text-[#A1A1AA] leading-relaxed">{description}</p>
        <div className="flex items-center justify-end gap-2.5 pt-2">
          <button
            type="button"
            onClick={onCancel}
            className="px-3.5 py-2 rounded-md border border-[#2A2A32] text-xs font-medium text-[#A1A1AA] hover:text-white hover:bg-[#1A1A20]"
          >
            Cancel
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={onConfirm}
            className={`px-4 py-2 rounded-md text-xs font-semibold disabled:opacity-50 ${
              tone === 'danger'
                ? 'bg-rose-600 hover:bg-rose-500 text-white'
                : 'signal-btn'
            }`}
          >
            {busy ? 'Processing...' : confirmLabel}
          </button>
        </div>
      </div>
    </div>
  );
};
