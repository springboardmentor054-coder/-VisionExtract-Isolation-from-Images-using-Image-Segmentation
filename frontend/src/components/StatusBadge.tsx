import React from 'react';
import type { JobStatus, ReviewStatus } from '../types/api';

const JOB_STYLE: Record<JobStatus, string> = {
  PENDING: 'bg-zinc-900 text-zinc-300 border-zinc-700',
  VALIDATING: 'bg-sky-500/10 text-sky-300 border-sky-500/30',
  PROCESSING: 'bg-[#D4FF00]/10 text-[#D4FF00] border-[#D4FF00]/35',
  COMPLETED: 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30',
  FAILED: 'bg-rose-500/10 text-rose-300 border-rose-500/30',
  CANCELLED: 'bg-zinc-900 text-zinc-400 border-zinc-700',
};

const REVIEW_STYLE: Record<ReviewStatus, string> = {
  PENDING_REVIEW: 'bg-amber-500/10 text-amber-300 border-amber-500/30',
  NEEDS_REVIEW: 'bg-amber-500/15 text-amber-200 border-amber-500/35',
  APPROVED: 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30',
  REJECTED: 'bg-rose-500/10 text-rose-300 border-rose-500/30',
};

export const JobStatusBadge: React.FC<{ status: JobStatus }> = ({ status }) => (
  <span
    className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-sm font-mono text-[10px] uppercase tracking-wider font-medium border ${JOB_STYLE[status] || JOB_STYLE.PENDING}`}
  >
    {status === 'PROCESSING' && (
      <span className="h-1.5 w-1.5 rounded-full bg-[#D4FF00] animate-pulse" />
    )}
    {status}
  </span>
);

export const ReviewStatusBadge: React.FC<{ status: ReviewStatus }> = ({ status }) => (
  <span
    className={`inline-flex items-center px-2 py-0.5 rounded-sm font-mono text-[10px] uppercase tracking-wider font-medium border ${REVIEW_STYLE[status] || REVIEW_STYLE.PENDING_REVIEW}`}
  >
    {status.replace('_', ' ')}
  </span>
);

export const ApprovalSourceBadge: React.FC<{ source: string }> = ({ source }) => {
  if (source === 'AUTO_AGENT') {
    return (
      <span className="inline-flex items-center px-2 py-0.5 rounded-sm font-mono text-[10px] uppercase tracking-wider bg-[#D4FF00]/10 text-[#D4FF00] border border-[#D4FF00]/30">
        Agent Accepted
      </span>
    );
  }
  if (source === 'HUMAN_REVIEWER') {
    return (
      <span className="inline-flex items-center px-2 py-0.5 rounded-sm font-mono text-[10px] uppercase tracking-wider bg-sky-500/10 text-sky-300 border border-sky-500/30">
        Human Approved
      </span>
    );
  }
  if (source === 'REJECTED') {
    return (
      <span className="inline-flex items-center px-2 py-0.5 rounded-sm font-mono text-[10px] uppercase tracking-wider bg-rose-500/10 text-rose-300 border border-rose-500/30">
        Rejected
      </span>
    );
  }
  return (
    <span className="inline-flex items-center px-2 py-0.5 rounded-sm font-mono text-[10px] uppercase tracking-wider bg-[#18181D] text-[#A1A1AA] border border-[#2A2A32]">
      Unapproved
    </span>
  );
};

export const SignalMeter: React.FC<{
  label: string;
  value: number | null | undefined;
  hint?: string;
}> = ({ label, value, hint }) => {
  const safeVal =
    typeof value === 'number' && Number.isFinite(value) ? Math.max(0, Math.min(1, value)) : 0;
  const pct = Math.round(safeVal * 100);
  const barColor =
    safeVal >= 0.75 ? 'bg-[#D4FF00]' : safeVal >= 0.45 ? 'bg-amber-400' : 'bg-rose-400';

  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-[11px]">
        <span className="text-[#A1A1AA]" title={hint}>
          {label}
        </span>
        <span className="font-mono text-[#FAFAFA] tabular-nums">{safeVal.toFixed(2)}</span>
      </div>
      <div className="h-1 w-full bg-[#222228] overflow-hidden">
        <div
          className={`h-full transition-all duration-200 ${barColor}`}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
};
