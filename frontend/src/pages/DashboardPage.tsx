import React from 'react';
import { Link } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  Activity,
  AlertCircle,
  ArrowRight,
  Bot,
  CheckCircle2,
  Clock,
  Film,
  Package,
  ShieldAlert,
  UploadCloud,
  XCircle,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { apiClient } from '../api/client';
import { MetricCard, PageHeader, SkeletonCard } from '../components/DesignSystem';
import { EmptyState } from '../components/EmptyState';
import { ErrorBanner } from '../components/ErrorBanner';
import { PipelineDiagram } from '../components/PipelineDiagram';
import { JobStatusBadge } from '../components/StatusBadge';

export const DashboardPage: React.FC = () => {
  const metricsQuery = useQuery({
    queryKey: ['system-metrics'],
    queryFn: apiClient.getSystemMetrics,
    refetchInterval: 10000,
  });

  const jobsQuery = useQuery({
    queryKey: ['jobs', { limit: 6 }],
    queryFn: () => apiClient.listJobs({ limit: 6, offset: 0 }),
    refetchInterval: 10000,
  });

  const agentLogsQuery = useQuery({
    queryKey: ['agent-logs-dashboard'],
    queryFn: () => apiClient.listAgentLogs({ limit: 6 }),
    refetchInterval: 12000,
  });

  const escalationsQuery = useQuery({
    queryKey: ['agent-escalations-dashboard'],
    queryFn: () => apiClient.getAgentEscalations(),
    refetchInterval: 15000,
  });

  const metrics = metricsQuery.data;
  const recentJobs = jobsQuery.data ?? [];
  const recentAgentLogs = agentLogsQuery.data ?? [];
  const escalations = escalationsQuery.data ?? [];

  const reviewChartData = metrics
    ? [
        { name: 'Awaiting Review', count: metrics.pending_review_products, color: '#F59E0B' },
        { name: 'Agent Accepted', count: metrics.auto_approved_products, color: '#8B5CF6' },
        { name: 'Human Approved', count: metrics.human_approved_products, color: '#10B981' },
        { name: 'Rejected', count: metrics.rejected_products, color: '#F43F5E' },
        { name: 'Pending Dups', count: metrics.pending_duplicates, color: '#3B82F6' },
      ]
    : [];

  const jobOutcomeData = metrics
    ? [
        { name: 'Completed', count: metrics.completed_jobs, color: '#10B981' },
        { name: 'Failed', count: metrics.failed_jobs, color: '#F43F5E' },
        { name: 'Cancelled', count: metrics.cancelled_jobs ?? 0, color: '#64748B' },
        { name: 'Active', count: metrics.active_jobs, color: '#3B82F6' },
      ]
    : [];

  const actionDistribution = metrics?.agent_action_distribution ?? [];
  const completionTrend = metrics?.job_completion_trend ?? [];

  return (
    <div className="space-y-6">
      <PageHeader
        title="Command Center"
        badge="Live System Telemetry"
        subtitle="Real-time SQLite database telemetry across video ingestion, YOLO/U-Net/OCR pipelines, autonomous agent executions, and human catalog review."
        actions={
          <>
            <Link
              to="/review"
              className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg border border-slate-700 bg-[#0D1322] hover:bg-slate-800 text-xs font-medium text-slate-200 transition-colors"
            >
              <Clock className="w-3.5 h-3.5 text-amber-400" />
              Review Queue
            </Link>
            <Link
              to="/upload"
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-gradient-to-r from-blue-600 to-violet-600 hover:from-blue-500 hover:to-violet-500 text-xs font-semibold text-white shadow-lg shadow-blue-500/20 transition-all"
            >
              <UploadCloud className="w-3.5 h-3.5" />
              Upload Video
            </Link>
          </>
        }
      />

      {metricsQuery.isError && (
        <ErrorBanner
          title="Unable to load platform metrics"
          message={(metricsQuery.error as Error).message}
          onRetry={() => metricsQuery.refetch()}
        />
      )}

      {/* B1. KPI Cards (7 real metrics) */}
      {metricsQuery.isLoading ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {Array.from({ length: 4 }).map((_, i) => (
            <SkeletonCard key={i} heightClass="h-28" />
          ))}
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <MetricCard
            label="Videos Uploaded"
            value={metrics?.total_jobs}
            icon={<Film className="w-4 h-4 text-blue-400" />}
            footer={
              <span className="tabular-nums">
                <span className="text-emerald-400">{metrics?.completed_jobs ?? 0} completed</span>
                {' · '}
                <span className="text-rose-400">{metrics?.failed_jobs ?? 0} failed</span>
              </span>
            }
          />
          <MetricCard
            label="Completed / Failed Jobs"
            value={metrics?.completed_jobs}
            icon={<CheckCircle2 className="w-4 h-4 text-emerald-400" />}
            footer={
              <span className="inline-flex items-center gap-2 tabular-nums">
                <span className="inline-flex items-center gap-1 text-rose-400">
                  <XCircle className="w-3 h-3" /> {metrics?.failed_jobs ?? 0} failed
                </span>
                <span>· {metrics?.active_jobs ?? 0} active</span>
              </span>
            }
          />
          <MetricCard
            label="Products Extracted"
            value={metrics?.total_products}
            icon={<Package className="w-4 h-4 text-violet-400" />}
            footer={
              <span className="tabular-nums">
                <span className="text-emerald-400">{metrics?.approved_products ?? 0} approved</span>
                {' · '}
                <span className="text-amber-300">{metrics?.pending_review_products ?? 0} awaiting review</span>
              </span>
            }
          />
          <MetricCard
            label="Agent Executions"
            value={metrics?.total_agent_steps}
            icon={<Bot className="w-4 h-4 text-blue-300" />}
            footer={
              <span className="tabular-nums">
                <span className="text-amber-300">{metrics?.total_escalations ?? 0} escalated</span>
                {' · '}
                <span>{metrics?.pending_duplicates ?? 0} dup pairs</span>
              </span>
            }
          />
        </div>
      )}

      {/* B2. Processing Analytics (Real Charts with Honest Empty States) */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="glass-panel rounded-xl p-5 space-y-3">
          <div>
            <h2 className="text-sm font-semibold text-white">Review Status &amp; Approval Mix</h2>
            <p className="text-xs text-slate-400">
              Non-archived catalog records grouped by verification status
            </p>
          </div>
          {metrics && metrics.total_products > 0 ? (
            <div className="h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={reviewChartData} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
                  <XAxis dataKey="name" stroke="#64748B" fontSize={11} tickLine={false} />
                  <YAxis stroke="#64748B" fontSize={11} tickLine={false} allowDecimals={false} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#060A13',
                      borderColor: '#1E293B',
                      borderRadius: '8px',
                      fontSize: '12px',
                    }}
                  />
                  <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                    {reviewChartData.map((entry) => (
                      <Cell key={entry.name} fill={entry.color} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <EmptyState
              title="No catalog records yet"
              description="Upload and process a video to inspect product verification counts."
            />
          )}
        </section>

        <section className="glass-panel rounded-xl p-5 space-y-3">
          <div>
            <h2 className="text-sm font-semibold text-white">Agent Action Distribution</h2>
            <p className="text-xs text-slate-400">
              Persisted policy tool invocations across `agent_execution_logs`
            </p>
          </div>
          {actionDistribution.length > 0 ? (
            <div className="h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={actionDistribution}
                  layout="vertical"
                  margin={{ top: 4, right: 16, left: 20, bottom: 0 }}
                >
                  <XAxis type="number" stroke="#64748B" fontSize={11} allowDecimals={false} />
                  <YAxis
                    type="category"
                    dataKey="action"
                    stroke="#94A3B8"
                    fontSize={10}
                    width={135}
                    tickLine={false}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#060A13',
                      borderColor: '#1E293B',
                      borderRadius: '8px',
                      fontSize: '12px',
                    }}
                  />
                  <Bar dataKey="count" fill="#8B5CF6" radius={[0, 6, 6, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <EmptyState
              title="No agent tool logs yet"
              description="Agent tool frequencies appear here once a job executes autonomous orchestration."
            />
          )}
        </section>

        <section className="glass-panel rounded-xl p-5 space-y-3">
          <div>
            <h2 className="text-sm font-semibold text-white">Job Completion Trend</h2>
            <p className="text-xs text-slate-400">Daily video job outcomes grouped by creation date</p>
          </div>
          {completionTrend.length > 0 ? (
            <div className="h-52 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={completionTrend} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
                  <XAxis dataKey="date" stroke="#64748B" fontSize={11} tickLine={false} />
                  <YAxis stroke="#64748B" fontSize={11} tickLine={false} allowDecimals={false} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#060A13',
                      borderColor: '#1E293B',
                      borderRadius: '8px',
                      fontSize: '12px',
                    }}
                  />
                  <Area type="monotone" dataKey="completed" stroke="#10B981" fill="#10B98133" />
                  <Area type="monotone" dataKey="failed" stroke="#F43F5E" fill="#F43F5E33" />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <EmptyState
              title="No historical job dates recorded"
              description="Timeline data populates automatically as videos are processed."
            />
          )}
        </section>

        <section className="glass-panel rounded-xl p-5 space-y-3">
          <div>
            <h2 className="text-sm font-semibold text-white">Processing Outcomes Breakdown</h2>
            <p className="text-xs text-slate-400">Success, failure, cancellation, and active counts</p>
          </div>
          {metrics && metrics.total_jobs > 0 ? (
            <div className="h-52 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={jobOutcomeData} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
                  <XAxis dataKey="name" stroke="#64748B" fontSize={11} tickLine={false} />
                  <YAxis stroke="#64748B" fontSize={11} tickLine={false} allowDecimals={false} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#060A13',
                      borderColor: '#1E293B',
                      borderRadius: '8px',
                      fontSize: '12px',
                    }}
                  />
                  <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                    {jobOutcomeData.map((entry) => (
                      <Cell key={entry.name} fill={entry.color} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <EmptyState
              title="No job outcome data"
              description="Submit a product video to measure background worker completion outcomes."
            />
          )}
        </section>
      </div>

      {/* B4. Explanatory Pipeline Visualization */}
      <PipelineDiagram />

      {/* B3. Recent Activity (Jobs + Agent Decisions + Escalations) */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <section className="lg:col-span-2 glass-panel rounded-xl overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-800/80 flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-white">Recent Video Processing Activity</h2>
              <p className="text-xs text-slate-400">Latest ingestion jobs with worker metrics</p>
            </div>
            <Link
              to="/jobs"
              className="inline-flex items-center gap-1 text-xs font-medium text-blue-400 hover:text-blue-300"
            >
              All Jobs <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>

          {jobsQuery.isError ? (
            <div className="p-5">
              <ErrorBanner
                message={(jobsQuery.error as Error).message}
                onRetry={() => jobsQuery.refetch()}
              />
            </div>
          ) : recentJobs.length === 0 ? (
            <div className="p-5">
              <EmptyState
                title="No videos uploaded yet"
                description="Get started by uploading an MP4, MOV, AVI, or MKV product video."
                action={
                  <Link
                    to="/upload"
                    className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-xs font-semibold text-white"
                  >
                    <UploadCloud className="w-3.5 h-3.5" />
                    Upload First Video
                  </Link>
                }
              />
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-[#060A13]/60 text-slate-400 uppercase tracking-wider text-[11px]">
                  <tr>
                    <th className="px-4 py-3 font-medium">Job</th>
                    <th className="px-4 py-3 font-medium">File</th>
                    <th className="px-4 py-3 font-medium">Status</th>
                    <th className="px-4 py-3 font-medium">Detections / Tracks</th>
                    <th className="px-4 py-3 font-medium text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {recentJobs.map((job) => (
                    <tr key={job.id} className="hover:bg-slate-800/30 transition-colors">
                      <td className="px-4 py-3 font-mono text-slate-300">#{job.id}</td>
                      <td className="px-4 py-3 text-slate-200 font-medium max-w-[200px] truncate">
                        {job.original_filename}
                      </td>
                      <td className="px-4 py-3">
                        <JobStatusBadge status={job.status} />
                      </td>
                      <td className="px-4 py-3 font-mono text-slate-300 tabular-nums">
                        {job.detections_count} det · {job.tracks_count} trk
                      </td>
                      <td className="px-4 py-3 text-right">
                        {job.status === 'FAILED' ? (
                          <Link to="/jobs" className="inline-flex items-center gap-1 text-rose-400 underline">
                            <AlertCircle className="w-3.5 h-3.5" /> Inspect
                          </Link>
                        ) : (
                          <Link
                            to={`/catalog?video_job_id=${job.id}`}
                            className="text-blue-400 hover:text-blue-300 font-medium"
                          >
                            Products
                          </Link>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        <section className="glass-panel rounded-xl p-5 flex flex-col space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Activity className="w-4 h-4 text-violet-400" />
              <h2 className="text-sm font-semibold text-white">Latest Agent Decisions</h2>
            </div>
            <Link to="/agent" className="text-xs text-blue-400 hover:text-blue-300">
              Explorer
            </Link>
          </div>
          <div className="flex-1 space-y-2.5 overflow-y-auto max-h-72">
            {recentAgentLogs.length === 0 && escalations.length === 0 ? (
              <div className="text-xs text-slate-500 py-8 text-center">
                No agent execution steps recorded yet.
              </div>
            ) : (
              recentAgentLogs.map((log) => (
                <Link
                  key={log.id}
                  to={log.product_id ? `/products/${log.product_id}` : `/agent?job_id=${log.video_job_id}`}
                  className="block rounded-lg border border-slate-800 bg-[#070B14]/80 hover:border-blue-500/40 p-3 text-xs space-y-1 transition-colors"
                >
                  <div className="flex items-center justify-between font-mono">
                    <span className="text-blue-300">{log.selected_action}</span>
                    <span className="text-[10px] text-slate-400">
                      Job #{log.video_job_id}
                      {log.product_id ? ` · Prod #${log.product_id}` : ''}
                    </span>
                  </div>
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="text-slate-400 truncate max-w-[180px]">{log.decision_reason}</span>
                    <span className="text-amber-300 font-mono shrink-0">{log.state_after}</span>
                  </div>
                </Link>
              ))
            )}
            {escalations.length > 0 && recentAgentLogs.length === 0 && (
              escalations.slice(0, 4).map((esc) => (
                <div
                  key={esc.log_id}
                  className="rounded-lg border border-slate-800 bg-[#070B14]/80 p-3 text-xs space-y-1"
                >
                  <div className="flex items-center gap-1.5 font-mono text-amber-300">
                    <ShieldAlert className="w-3.5 h-3.5" /> Job #{esc.video_job_id}
                  </div>
                  <p className="text-slate-400 line-clamp-2">{esc.escalation_reason}</p>
                </div>
              ))
            )}
          </div>
        </section>
      </div>
    </div>
  );
};
