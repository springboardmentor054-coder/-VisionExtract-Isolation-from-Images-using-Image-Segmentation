import React from 'react';
import { Link } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  Activity,
  AlertCircle,
  ArrowRight,
  Bot,
  CheckSquare,
  Layers,
  Package,
  PlayCircle,
  ShieldAlert,
  UploadCloud,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { apiClient } from '../api/client';
import { isDemoMode } from '../api/demoProvider';
import { AssetImage } from '../components/AssetImage';
import { PageHeader, SkeletonCard } from '../components/DesignSystem';
import { EmptyState } from '../components/EmptyState';
import { ErrorBanner } from '../components/ErrorBanner';
import { PipelineDiagram } from '../components/PipelineDiagram';
import { JobStatusBadge, ReviewStatusBadge } from '../components/StatusBadge';
import type { Product } from '../types/api';

export const DashboardPage: React.FC = () => {
  const demo = isDemoMode();

  const metricsQuery = useQuery({
    queryKey: ['system-metrics'],
    queryFn: apiClient.getSystemMetrics,
    refetchInterval: demo ? false : 10000,
  });

  const jobsQuery = useQuery({
    queryKey: ['jobs', { limit: 6 }],
    queryFn: () => apiClient.listJobs({ limit: 6, offset: 0 }),
    refetchInterval: demo ? false : 10000,
  });

  const productsQuery = useQuery({
    queryKey: ['dashboard-featured-products'],
    queryFn: () =>
      apiClient.listProductsPaged({
        sort_by: 'overall_confidence',
        sort_dir: 'desc',
        limit: 8,
        offset: 0,
      }),
    refetchInterval: demo ? false : 15000,
  });

  const agentLogsQuery = useQuery({
    queryKey: ['agent-logs-dashboard'],
    queryFn: () => apiClient.listAgentLogs({ limit: 6 }),
    refetchInterval: demo ? false : 12000,
  });

  const escalationsQuery = useQuery({
    queryKey: ['agent-escalations-dashboard'],
    queryFn: () => apiClient.getAgentEscalations(),
    refetchInterval: demo ? false : 15000,
  });

  const metrics = metricsQuery.data;
  const recentJobs = jobsQuery.data ?? [];
  const featuredProducts: Product[] = productsQuery.data?.items ?? [];
  const recentAgentLogs = agentLogsQuery.data ?? [];
  const escalations = escalationsQuery.data ?? [];

  const pickRgba = (p: Product): number | null =>
    p.assets.find((a) => a.asset_type === 'RGBA_CUTOUT' && a.is_primary)?.id ||
    p.assets.find((a) => a.asset_type === 'RGBA_CUTOUT')?.id ||
    p.assets[0]?.id ||
    null;

  const reviewChartData = metrics
    ? [
        { name: 'Awaiting Review', count: metrics.pending_review_products, color: '#FBBF24' },
        { name: 'Agent Accepted', count: metrics.auto_approved_products, color: '#D4FF00' },
        { name: 'Human Approved', count: metrics.human_approved_products, color: '#34D399' },
        { name: 'Rejected', count: metrics.rejected_products, color: '#FB7185' },
        { name: 'Pending Dups', count: metrics.pending_duplicates, color: '#38BDF8' },
      ]
    : [];

  const actionDistribution = metrics?.agent_action_distribution ?? [];

  return (
    <div className="space-y-8">
      <PageHeader
        eyebrow={demo ? 'RECORDED V4 TELEMETRY' : 'VISUAL INTELLIGENCE OS'}
        title="Command Center"
        badge={demo ? 'Static Demo Replay' : 'Live System Telemetry'}
        subtitle="Visual-first catalog telemetry across extracted RGBA product cutouts, recorded analysis sessions, identity verification status, and human review workload."
        actions={
          <>
            <Link
              to="/review"
              className="inline-flex items-center gap-2 px-3.5 py-2 rounded-sm border border-[#2A2A32] bg-[#111114] hover:border-[#D4FF00]/45 font-mono text-xs uppercase tracking-wider text-[#FAFAFA] transition-colors"
            >
              <CheckSquare className="w-3.5 h-3.5 text-[#D4FF00]" />
              Review Queue ({metrics?.pending_review_products ?? 0})
            </Link>
            <Link
              to={demo ? '/jobs/1' : '/upload'}
              className="signal-btn inline-flex items-center gap-2 px-4 py-2 rounded-sm font-mono text-xs uppercase tracking-wider"
            >
              {demo ? <PlayCircle className="w-3.5 h-3.5" /> : <UploadCloud className="w-3.5 h-3.5" />}
              {demo ? 'Open Analysis Workspace' : 'Upload Video'}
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

      {/* Compact Architectural Telemetry Strip (Replaces generic 4-card SaaS KPI grid) */}
      <div className="rounded-lg border border-[#222228] bg-[#111114] grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 divide-y md:divide-y-0 md:divide-x divide-[#222228]">
        {[
          {
            label: 'Sessions',
            value: metrics?.total_jobs ?? '—',
            sub: `${metrics?.completed_jobs ?? 0} completed`,
            accent: 'text-[#FAFAFA]',
          },
          {
            label: 'Products',
            value: metrics?.total_products ?? '—',
            sub: `${metrics?.approved_products ?? 0} approved`,
            accent: 'text-[#D4FF00]',
          },
          {
            label: 'Review Workload',
            value: metrics?.pending_review_products ?? '—',
            sub: 'awaiting human verification',
            accent: 'text-amber-300',
          },
          {
            label: 'Ambiguous Dups',
            value: metrics?.pending_duplicates ?? '—',
            sub: 'pair comparisons pending',
            accent: 'text-sky-300',
          },
          {
            label: 'Agent Steps',
            value: metrics?.total_agent_steps ?? '—',
            sub: `${metrics?.total_escalations ?? 0} escalations`,
            accent: 'text-[#FAFAFA]',
          },
          {
            label: 'Failed / Active',
            value: `${metrics?.failed_jobs ?? 0} / ${metrics?.active_jobs ?? 0}`,
            sub: 'worker queue health',
            accent: 'text-[#A1A1AA]',
          },
        ].map((item) => (
          <div key={item.label} className="p-4 space-y-1">
            <div className="font-mono text-[10px] uppercase tracking-widest text-[#71717A]">
              {item.label}
            </div>
            <div className={`font-display text-2xl font-semibold tabular-nums ${item.accent}`}>
              {item.value}
            </div>
            <div className="font-mono text-[10px] text-[#71717A] truncate">{item.sub}</div>
          </div>
        ))}
      </div>

      {/* Visual-First Section 1: Extracted Product Cutout Gallery */}
      <section className="space-y-4">
        <div className="flex items-center justify-between gap-2">
          <div>
            <div className="font-mono text-[10px] uppercase tracking-[0.2em] text-[#D4FF00]">
              VISUAL COLLECTION
            </div>
            <h2 className="font-display text-lg font-semibold text-[#FAFAFA]">
              Extracted RGBA Product Gallery
            </h2>
          </div>
          <Link
            to="/catalog"
            className="inline-flex items-center gap-1.5 font-mono text-xs uppercase tracking-wider text-[#D4FF00] hover:underline"
          >
            Full Catalog ({productsQuery.data?.total ?? 0}) <ArrowRight className="w-3.5 h-3.5" />
          </Link>
        </div>

        {productsQuery.isLoading ? (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            {Array.from({ length: 4 }).map((_, i) => (
              <SkeletonCard key={i} heightClass="h-56" />
            ))}
          </div>
        ) : featuredProducts.length === 0 ? (
          <EmptyState
            title="No extracted products yet"
            description="Process a video to inspect transparent RGBA cutouts and evidence-grounded attributes."
          />
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {featuredProducts.map((product) => (
              <Link
                key={product.id}
                to={`/products/${product.id}`}
                className="obsidian-card rounded-lg overflow-hidden flex flex-col group"
              >
                <div className="p-3 bg-[#0C0C0F] border-b border-[#222228]">
                  <AssetImage
                    assetId={pickRgba(product)}
                    alt={product.canonical_name}
                    checkerboard
                    className="w-full h-40"
                  />
                </div>
                <div className="p-3.5 space-y-2 flex-1 flex flex-col justify-between">
                  <div className="space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-[10px] text-[#71717A]">
                        #{product.id} · Job #{product.primary_video_job_id ?? '—'}
                      </span>
                      <ReviewStatusBadge status={product.review_status} />
                    </div>
                    <div className="text-sm font-semibold text-[#FAFAFA] group-hover:text-[#D4FF00] transition-colors line-clamp-1">
                      {product.canonical_name}
                    </div>
                  </div>
                  <div className="flex items-center justify-between font-mono text-[11px] text-[#A1A1AA] pt-2 border-t border-[#1D1D22]">
                    <span>{product.category}</span>
                    <span className="text-[#D4FF00] tabular-nums">
                      sig {product.overall_confidence.toFixed(2)}
                    </span>
                  </div>
                </div>
              </Link>
            ))}
          </div>
        )}
      </section>

      {/* Asymmetric Middle Row: Recent Analysis Sessions (7 cols) + Identity & Agent Mix (5 cols) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <section className="lg:col-span-7 obsidian-panel rounded-lg overflow-hidden flex flex-col">
          <div className="px-5 py-4 border-b border-[#222228] flex items-center justify-between">
            <div>
              <h2 className="font-display text-sm font-semibold text-white">
                Recent Analysis Sessions
              </h2>
              <p className="text-xs text-[#71717A]">
                Click any recorded video session to launch the 3-panel Analysis Workspace
              </p>
            </div>
            <Link
              to="/jobs"
              className="inline-flex items-center gap-1 font-mono text-[11px] uppercase tracking-wider text-[#D4FF00] hover:underline"
            >
              All Sessions <ArrowRight className="w-3.5 h-3.5" />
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
                    className="signal-btn inline-flex items-center gap-2 px-4 py-2 rounded-sm font-mono text-xs uppercase"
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
                <thead className="bg-[#0C0C0F] text-[#71717A] font-mono uppercase tracking-wider text-[10px]">
                  <tr>
                    <th className="px-4 py-3 font-medium">Session</th>
                    <th className="px-4 py-3 font-medium">Video Source</th>
                    <th className="px-4 py-3 font-medium">Status</th>
                    <th className="px-4 py-3 font-medium">Telemetry</th>
                    <th className="px-4 py-3 font-medium text-right">Workspace</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1D1D22]">
                  {recentJobs.map((job) => (
                    <tr key={job.id} className="hover:bg-[#16161B] transition-colors">
                      <td className="px-4 py-3 font-mono text-[#A1A1AA]">#{job.id}</td>
                      <td className="px-4 py-3 text-[#FAFAFA] font-medium max-w-[200px] truncate">
                        {job.original_filename}
                      </td>
                      <td className="px-4 py-3">
                        <JobStatusBadge status={job.status} />
                      </td>
                      <td className="px-4 py-3 font-mono text-[#A1A1AA] tabular-nums">
                        {job.detections_count} det · {job.tracks_count} trk
                        {job.processing_time_sec !== null
                          ? ` · ${job.processing_time_sec.toFixed(1)}s`
                          : ''}
                      </td>
                      <td className="px-4 py-3 text-right whitespace-nowrap space-x-2">
                        {job.status === 'FAILED' ? (
                          <Link
                            to="/jobs"
                            className="inline-flex items-center gap-1 text-rose-400 underline"
                          >
                            <AlertCircle className="w-3.5 h-3.5" /> Inspect
                          </Link>
                        ) : (
                          <>
                            <Link
                              to={`/jobs/${job.id}`}
                              className="inline-flex items-center gap-1 font-mono text-[11px] text-[#D4FF00] hover:underline"
                            >
                              <Layers className="w-3 h-3" /> Analyze
                            </Link>
                            <Link
                              to={`/catalog?video_job_id=${job.id}`}
                              className="inline-flex items-center gap-1 font-mono text-[11px] text-[#A1A1AA] hover:text-white"
                            >
                              <Package className="w-3 h-3" /> Catalog
                            </Link>
                          </>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        <section className="lg:col-span-5 obsidian-panel rounded-lg p-5 space-y-4">
          <div>
            <h2 className="font-display text-sm font-semibold text-white">
              Identity Verification &amp; Review Workload
            </h2>
            <p className="text-xs text-[#71717A]">
              Non-archived catalog records grouped by verification outcome
            </p>
          </div>
          {metrics && metrics.total_products > 0 ? (
            <div className="h-52 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={reviewChartData}
                  margin={{ top: 8, right: 8, left: -18, bottom: 0 }}
                >
                  <XAxis dataKey="name" stroke="#71717A" fontSize={10} tickLine={false} />
                  <YAxis stroke="#71717A" fontSize={10} tickLine={false} allowDecimals={false} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#09090B',
                      borderColor: '#222228',
                      borderRadius: '4px',
                      fontSize: '12px',
                    }}
                  />
                  <Bar dataKey="count" radius={[2, 2, 0, 0]}>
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
      </div>

      {/* Bottom Row: Agent Action Distribution + Latest Agent Decisions */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <section className="lg:col-span-6 obsidian-panel rounded-lg p-5 space-y-3">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="font-display text-sm font-semibold text-white">
                Agent Tool Execution Mix
              </h2>
              <p className="text-xs text-[#71717A]">
                Persisted tool actions across recorded agent_execution_logs
              </p>
            </div>
            <Bot className="w-4 h-4 text-[#D4FF00]" />
          </div>
          {actionDistribution.length > 0 ? (
            <div className="h-52 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={actionDistribution}
                  layout="vertical"
                  margin={{ top: 4, right: 12, left: 20, bottom: 0 }}
                >
                  <XAxis type="number" stroke="#71717A" fontSize={10} allowDecimals={false} />
                  <YAxis
                    type="category"
                    dataKey="action"
                    stroke="#A1A1AA"
                    fontSize={10}
                    width={135}
                    tickLine={false}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#09090B',
                      borderColor: '#222228',
                      borderRadius: '4px',
                      fontSize: '12px',
                    }}
                  />
                  <Bar dataKey="count" fill="#D4FF00" radius={[0, 2, 2, 0]} />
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

        <section className="lg:col-span-6 obsidian-panel rounded-lg p-5 flex flex-col space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Activity className="w-4 h-4 text-[#D4FF00]" />
              <h2 className="font-display text-sm font-semibold text-white">
                Latest Agent Decisions
              </h2>
            </div>
            <Link
              to="/agent"
              className="font-mono text-[11px] uppercase tracking-wider text-[#D4FF00] hover:underline"
            >
              Explorer →
            </Link>
          </div>
          <div className="flex-1 space-y-2 overflow-y-auto max-h-56">
            {recentAgentLogs.length === 0 && escalations.length === 0 ? (
              <div className="text-xs text-[#71717A] py-8 text-center">
                No agent execution steps recorded yet.
              </div>
            ) : (
              recentAgentLogs.map((log) => (
                <Link
                  key={log.id}
                  to={
                    log.product_id
                      ? `/products/${log.product_id}`
                      : `/agent?job_id=${log.video_job_id}`
                  }
                  className="block rounded-md border border-[#222228] bg-[#0C0C0F] hover:border-[#D4FF00]/45 p-3 text-xs space-y-1 transition-colors"
                >
                  <div className="flex items-center justify-between font-mono">
                    <span className="text-[#D4FF00]">{log.selected_action}</span>
                    <span className="text-[10px] text-[#71717A]">
                      Job #{log.video_job_id}
                      {log.product_id ? ` · Prod #${log.product_id}` : ''}
                    </span>
                  </div>
                  <p className="text-[#A1A1AA] line-clamp-2">{log.decision_reason}</p>
                </Link>
              ))
            )}
          </div>
          {escalations.length > 0 && (
            <div className="pt-2 border-t border-[#222228] flex items-center justify-between text-[11px] font-mono text-amber-300">
              <span className="inline-flex items-center gap-1.5">
                <ShieldAlert className="w-3.5 h-3.5" />
                {escalations.length} human-review escalation(s) recorded
              </span>
              <Link to="/review" className="text-[#D4FF00] hover:underline">
                Resolve →
              </Link>
            </div>
          )}
        </section>
      </div>

      {/* Pipeline Stage Architecture Reference */}
      <PipelineDiagram />
    </div>
  );
};
