import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Bot, Eye, Film, Package, PlayCircle, RefreshCw, StopCircle } from 'lucide-react';
import { apiClient } from '../api/client';
import { ConfirmDialog, PageHeader } from '../components/DesignSystem';
import { EmptyState } from '../components/EmptyState';
import { ErrorBanner } from '../components/ErrorBanner';
import { JobStatusBadge } from '../components/StatusBadge';
import { useToast } from '../components/ToastContext';
import type { JobStatus, VideoJob } from '../types/api';

const STATUS_FILTERS: Array<{ label: string; value: JobStatus | 'ALL' }> = [
  { label: 'All Jobs', value: 'ALL' },
  { label: 'Pending', value: 'PENDING' },
  { label: 'Processing', value: 'PROCESSING' },
  { label: 'Completed', value: 'COMPLETED' },
  { label: 'Failed', value: 'FAILED' },
  { label: 'Cancelled', value: 'CANCELLED' },
];

export const JobsPage: React.FC = () => {
  const queryClient = useQueryClient();
  const { pushToast } = useToast();
  const [statusFilter, setStatusFilter] = useState<JobStatus | 'ALL'>('ALL');
  const [selectedJobId, setSelectedJobId] = useState<number | null>(null);
  const [cancelTargetId, setCancelTargetId] = useState<number | null>(null);

  const jobsQuery = useQuery({
    queryKey: ['jobs', { status: statusFilter }],
    queryFn: () =>
      apiClient.listJobs({
        status: statusFilter === 'ALL' ? undefined : statusFilter,
        limit: 100,
      }),
    refetchInterval: (query) => {
      const hasActive = (query.state.data ?? []).some((j) =>
        ['PENDING', 'VALIDATING', 'PROCESSING'].includes(j.status)
      );
      return hasActive ? 2000 : 12000;
    },
  });

  const jobAgentQuery = useQuery({
    queryKey: ['job-agent-history', selectedJobId],
    queryFn: () => apiClient.getJobAgentHistory(selectedJobId!),
    enabled: selectedJobId !== null,
  });

  const retryMutation = useMutation({
    mutationFn: (jobId: number) => apiClient.retryJob(jobId),
    onSuccess: (job) => {
      pushToast({ title: `Re-queued Job #${job.id}`, tone: 'info' });
      queryClient.invalidateQueries({ queryKey: ['jobs'] });
      queryClient.invalidateQueries({ queryKey: ['system-metrics'] });
    },
  });

  const cancelMutation = useMutation({
    mutationFn: (jobId: number) => apiClient.cancelJob(jobId),
    onSuccess: (job) => {
      setCancelTargetId(null);
      pushToast({ title: `Job #${job.id} status: ${job.status}`, tone: 'warning' });
      queryClient.invalidateQueries({ queryKey: ['jobs'] });
      queryClient.invalidateQueries({ queryKey: ['system-metrics'] });
    },
  });

  const jobs: VideoJob[] = jobsQuery.data ?? [];
  const selectedJob = jobs.find((j) => j.id === selectedJobId) ?? null;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Processing Jobs"
        badge="Persistent Queue"
        subtitle="Inspect queued, active, completed, failed, and cancelled video extraction jobs with atomic lock telemetry."
        actions={
          <div className="flex flex-wrap gap-1.5">
            {STATUS_FILTERS.map((f) => (
              <button
                key={f.value}
                type="button"
                onClick={() => setStatusFilter(f.value)}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors ${
                  statusFilter === f.value
                    ? 'bg-blue-500/20 border-blue-500/40 text-blue-200'
                    : 'bg-[#0D1322] border-slate-800 text-slate-400 hover:text-slate-200'
                }`}
              >
                {f.label}
              </button>
            ))}
          </div>
        }
      />

      {jobsQuery.isError && (
        <ErrorBanner
          title="Unable to fetch processing jobs"
          message={(jobsQuery.error as Error).message}
          onRetry={() => jobsQuery.refetch()}
        />
      )}
      {retryMutation.isError && (
        <ErrorBanner title="Job Retry Error" message={(retryMutation.error as Error).message} />
      )}
      {cancelMutation.isError && (
        <ErrorBanner title="Job Cancellation Error" message={(cancelMutation.error as Error).message} />
      )}

      {!jobsQuery.isLoading && jobs.length === 0 ? (
        <EmptyState
          title="No matching video jobs"
          description="No jobs found for the active status filter. Upload a video to start processing."
          action={
            <Link
              to="/upload"
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-xs font-semibold text-white"
            >
              <Film className="w-3.5 h-3.5" />
              Upload Video
            </Link>
          }
        />
      ) : (
        <div className="glass-panel rounded-xl overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-[#060A13]/70 text-slate-400 uppercase tracking-wider text-[11px]">
                <tr>
                  <th className="px-4 py-3 font-medium">Job ID</th>
                  <th className="px-4 py-3 font-medium">Filename</th>
                  <th className="px-4 py-3 font-medium">Status</th>
                  <th className="px-4 py-3 font-medium">Progress</th>
                  <th className="px-4 py-3 font-medium">Frames</th>
                  <th className="px-4 py-3 font-medium">Detections / Tracks</th>
                  <th className="px-4 py-3 font-medium">Duration</th>
                  <th className="px-4 py-3 font-medium">Error / Notes</th>
                  <th className="px-4 py-3 font-medium text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80">
                {jobs.map((job) => (
                  <tr
                    key={job.id}
                    className={`hover:bg-slate-800/30 transition-colors ${
                      selectedJobId === job.id ? 'bg-blue-500/5' : ''
                    }`}
                  >
                    <td className="px-4 py-3 font-mono text-slate-300">#{job.id}</td>
                    <td className="px-4 py-3 font-medium text-slate-100 max-w-[180px] truncate" title={job.original_filename}>
                      {job.original_filename}
                    </td>
                    <td className="px-4 py-3">
                      <JobStatusBadge status={job.status} />
                    </td>
                    <td className="px-4 py-3 font-mono text-slate-300 tabular-nums">
                      {Math.round(job.progress_percent)}% · <span className="text-slate-400">{job.current_stage}</span>
                    </td>
                    <td className="px-4 py-3 font-mono text-slate-300 tabular-nums">
                      {job.sampled_frames} / {job.total_frames ?? '—'}
                    </td>
                    <td className="px-4 py-3 font-mono text-slate-300 tabular-nums">
                      {job.detections_count} det · {job.tracks_count} trk
                    </td>
                    <td className="px-4 py-3 font-mono text-slate-300 tabular-nums">
                      {job.processing_time_sec !== null ? `${job.processing_time_sec.toFixed(2)}s` : '—'}
                    </td>
                    <td className="px-4 py-3 text-rose-300 max-w-[200px] truncate" title={job.error_message || ''}>
                      {job.error_message || '—'}
                    </td>
                    <td className="px-4 py-3 text-right whitespace-nowrap space-x-1.5">
                      <Link
                        to={`/jobs/${job.id}`}
                        className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-cyan-500/40 bg-cyan-500/15 hover:bg-cyan-500/25 text-cyan-200 font-medium"
                      >
                        <PlayCircle className="w-3 h-3" />
                        Inspect Video
                      </Link>
                      <button
                        type="button"
                        onClick={() => setSelectedJobId(selectedJobId === job.id ? null : job.id)}
                        className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-slate-700 hover:bg-slate-800 text-slate-200"
                      >
                        <Eye className="w-3 h-3" />
                        Details
                      </button>
                      <Link
                        to={`/catalog?video_job_id=${job.id}`}
                        className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-slate-700 hover:bg-slate-800 text-blue-300"
                      >
                        <Package className="w-3 h-3" />
                        Catalog
                      </Link>
                      {['PENDING', 'VALIDATING', 'PROCESSING'].includes(job.status) && (
                        <button
                          type="button"
                          onClick={() => setCancelTargetId(job.id)}
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-amber-500/40 bg-amber-500/15 hover:bg-amber-500/25 text-amber-200 font-medium"
                        >
                          <StopCircle className="w-3 h-3" />
                          Cancel
                        </button>
                      )}
                      {job.status === 'FAILED' && (
                        <button
                          type="button"
                          onClick={() => retryMutation.mutate(job.id)}
                          disabled={retryMutation.isPending}
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-rose-600 hover:bg-rose-500 text-white font-medium"
                        >
                          <RefreshCw className="w-3 h-3" />
                          Retry
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Selected Job Details & Agent Execution Log */}
      {selectedJob && (
        <section className="glass-panel rounded-xl p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
            <div>
              <h2 className="text-base font-semibold text-white">
                Job #{selectedJob.id} — {selectedJob.original_filename}
              </h2>
              <p className="text-xs font-mono text-slate-400">
                SHA-256: {selectedJob.sha256_hash || 'N/A'} · Resolution:{' '}
                {selectedJob.width ?? '?'}×{selectedJob.height ?? '?'} · FPS:{' '}
                {selectedJob.fps ?? '?'} · Retries: {selectedJob.retry_count}/{selectedJob.max_retries}
              </p>
            </div>
            <Link
              to={`/agent?job_id=${selectedJob.id}`}
              className="inline-flex items-center gap-1.5 text-xs text-violet-300 hover:text-violet-200"
            >
              <Bot className="w-4 h-4" />
              Open Full Agent Activity
            </Link>
          </div>

          <div className="space-y-2">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Persisted Agent Execution Steps ({jobAgentQuery.data?.length ?? 0})
            </h3>
            {jobAgentQuery.isLoading ? (
              <div className="text-xs text-slate-400">Loading agent decisions...</div>
            ) : (jobAgentQuery.data ?? []).length === 0 ? (
              <div className="text-xs text-slate-500">No agent execution logs recorded for this job yet.</div>
            ) : (
              <div className="space-y-2 max-h-64 overflow-y-auto">
                {(jobAgentQuery.data ?? []).map((log) => (
                  <div
                    key={log.id}
                    className="rounded-lg border border-slate-800 bg-[#070B14] p-3 text-xs flex flex-col sm:flex-row sm:items-center justify-between gap-2"
                  >
                    <div className="space-y-0.5">
                      <div className="font-mono text-slate-200">
                        Product #{log.product_id ?? 'N/A'} · Step {log.step_index}:{' '}
                        <span className="text-blue-300">{log.selected_action}</span> ({log.tool_name})
                      </div>
                      <div className="text-slate-400">{log.decision_reason}</div>
                    </div>
                    <div className="font-mono text-[11px] text-slate-400 shrink-0">
                      {log.state_before} → <span className="text-slate-200">{log.state_after}</span> ·{' '}
                      {log.duration_ms.toFixed(1)}ms
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </section>
      )}

      <ConfirmDialog
        open={cancelTargetId !== null}
        title={`Cancel VideoJob #${cancelTargetId}?`}
        description="Pending jobs cancel immediately; active jobs transition cleanly to CANCELLED at the next stage boundary."
        confirmLabel="Cancel Job"
        busy={cancelMutation.isPending}
        onCancel={() => setCancelTargetId(null)}
        onConfirm={() => cancelTargetId !== null && cancelMutation.mutate(cancelTargetId)}
      />
    </div>
  );
};
