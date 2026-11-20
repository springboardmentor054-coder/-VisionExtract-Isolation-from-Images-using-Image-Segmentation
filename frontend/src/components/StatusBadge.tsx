import React from 'react';
import type { JobStatus, ReviewStatus } from '../types/api';

const JOB_STYLE: Record<JobStatus, string> = {
  PENDING: 'bg-slate-800/80 text-slate-300 border-slate-700',
  VALIDATING: 'bg-sky-500/15 text-sky-300 border-sky-500/30',
  PROCESSING: 'bg-blue-500/15 text-blue-300 border-blue-500/30',
  COMPLETED: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  FAILED: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
  CANCELLED: 'bg-zinc-800 text-zinc-400 border-zinc-700',
};

const REVIEW_STYLE: Record<ReviewStatus, string> = {
  PENDING_REVIEW: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
  NEEDS_REVIEW: 'bg-orange-500/15 text-orange-300 border-orange-500/30',
  APPROVED: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  REJECTED: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
};

export const JobStatusBadge: React.FC<{ status: JobStatus }> = ({ status }) => (
  <span
    className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-medium border ${JOB_STYLE[status] || JOB_STYLE.PENDING}`}
  >
    {status === 'PROCESSING' && (
      <span className="h-1.5 w-1.5 rounded-full bg-blue-400 animate-pulse" />
    )}
    {status}
  </span>
);

export const ReviewStatusBadge: React.FC<{ status: ReviewStatus }> = ({ status }) => (
  <span
    className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium border ${REVIEW_STYLE[status] || REVIEW_STYLE.PENDING_REVIEW}`}
  >
    {status.replace('_', ' ')}
  </span>
);

export const ApprovalSourceBadge: React.FC<{ source: string }> = ({ source }) => {
  if (source === 'AUTO_AGENT') {
    return (
      <span className="inline-flex items-center px-2 py-0.5 rounded text-[11px] font-medium bg-violet-500/15 text-violet-300 border border-violet-500/30">
        Agent Accepted
      </span>
    );
  }
  if (source === 'HUMAN_REVIEWER') {
    return (
      <span className="inline-flex items-center px-2 py-0.5 rounded text-[11px] font-medium bg-blue-500/15 text-blue-300 border border-blue-500/30">
        Human Approved
      </span>
    );
  }
  if (source === 'REJECTED') {
    return (
      <span className="inline-flex items-center px-2 py-0.5 rounded text-[11px] font-medium bg-rose-500/10 text-rose-300 border border-rose-500/30">
        Rejected
      </span>
    );
  }
  return (
    <span className="inline-flex items-center px-2 py-0.5 rounded text-[11px] font-medium bg-slate-800 text-slate-400 border border-slate-700">
      Unapproved
    </span>
  );
};

export const SignalMeter: React.FC<{
  label: string;
  value: number | null | undefined;
  hint?: string;
}> = ({ label, value, hint }) => {
  const safeVal = typeof value === 'number' && Number.isFinite(value) ? Math.max(0, Math.min(1, value)) : 0;
  const pct = Math.round(safeVal * 100);
  const barColor =
    safeVal >= 0.7 ? 'bg-emerald-500' : safeVal >= 0.45 ? 'bg-amber-500' : 'bg-rose-500';

  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-xs">
        <span className="text-slate-400" title={hint}>
          {label}
        </span>
        <span className="font-mono text-slate-200 tabular-nums">{safeVal.toFixed(2)}</span>
      </div>
      <div className="h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
        <div className={`h-full rounded-full transition-all ${barColor}`} style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
};
