import React, { useMemo, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  ArrowRight,
  Bot,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  GitBranch,
  Table2,
  XCircle,
} from 'lucide-react';
import { apiClient } from '../api/client';
import { PageHeader } from '../components/DesignSystem';
import { EmptyState } from '../components/EmptyState';
import { ErrorBanner } from '../components/ErrorBanner';
import type { AgentExecutionLog } from '../types/api';

const STATE_BADGE: Record<string, string> = {
  INSPECTING: 'bg-sky-500/15 text-sky-300 border-sky-500/30',
  SELECTING_ALTERNATIVE_FRAME: 'bg-blue-500/15 text-blue-300 border-blue-500/30',
  RETRYING_SEGMENTATION: 'bg-violet-500/15 text-violet-300 border-violet-500/30',
  RETRYING_OCR: 'bg-indigo-500/15 text-indigo-300 border-indigo-500/30',
  RECHECKING_IDENTITY: 'bg-cyan-500/15 text-cyan-300 border-cyan-500/30',
  FLAGGING_CONFLICTS: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
  ACCEPTED_BY_AGENT: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  ESCALATED_TO_HUMAN_REVIEW: 'bg-orange-500/15 text-orange-300 border-orange-500/30',
  FAILED_ESCALATED: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
};

export const AgentActivityPage: React.FC = () => {
  const [searchParams] = useSearchParams();
  const initialJobId = searchParams.get('job_id') || '';

  const [jobIdFilter, setJobIdFilter] = useState(initialJobId);
  const [stateFilter, setStateFilter] = useState('');
  const [viewMode, setViewMode] = useState<'timeline' | 'table'>('timeline');
  const [expandedId, setExpandedId] = useState<number | null>(null);

  const logsQuery = useQuery({
    queryKey: ['agent-logs', { jobIdFilter, stateFilter }],
    queryFn: () =>
      apiClient.listAgentLogs({
        video_job_id: jobIdFilter ? Number(jobIdFilter) : undefined,
        state_after: stateFilter || undefined,
        limit: 150,
      }),
    refetchInterval: 8000,
  });

  const logs = logsQuery.data ?? [];

  const groupedByProduct = useMemo(() => {
    const map = new Map<string, AgentExecutionLog[]>();
    for (const log of logs) {
      const key = `Job #${log.video_job_id} · Product #${log.product_id ?? 'N/A'}`;
      const list = map.get(key) || [];
      list.push(log);
      map.set(key, list);
    }
    return Array.from(map.entries()).map(([groupKey, entries]) => ({
      groupKey,
      entries: [...entries].sort((a, b) => a.step_index - b.step_index),
    }));
  }, [logs]);

  return (
    <div className="space-y-6">
      <PageHeader
        title="Agent Decision Explorer"
        badge="Policy-Driven FSM"
        subtitle="Inspect persisted finite-state transitions, tool retries, supporting quality/OCR evidence, and terminal accept or escalation rationales from agent_execution_logs (deterministic policy logic, non-LLM)."
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <input
              type="number"
              value={jobIdFilter}
              onChange={(e) => setJobIdFilter(e.target.value)}
              placeholder="Filter Job ID..."
              aria-label="Filter by VideoJob ID"
              className="w-32 rounded-lg border border-slate-700 bg-[#0D1322] px-3 py-1.5 text-xs text-white"
            />
            <select
              value={stateFilter}
              onChange={(e) => setStateFilter(e.target.value)}
              aria-label="Filter by resulting state"
              className="rounded-lg border border-slate-700 bg-[#0D1322] px-3 py-1.5 text-xs text-white"
            >
              <option value="">All States</option>
              <option value="ACCEPTED_BY_AGENT">ACCEPTED_BY_AGENT</option>
              <option value="ESCALATED_TO_HUMAN_REVIEW">ESCALATED_TO_HUMAN_REVIEW</option>
              <option value="FAILED_ESCALATED">FAILED_ESCALATED</option>
              <option value="INSPECTING">INSPECTING</option>
            </select>

            <div className="flex items-center rounded-lg border border-slate-800 bg-[#0D1322] p-0.5">
              <button
                type="button"
                onClick={() => setViewMode('timeline')}
                className={`inline-flex items-center gap-1 px-2.5 py-1 rounded text-xs font-medium ${
                  viewMode === 'timeline' ? 'bg-blue-600 text-white' : 'text-slate-400 hover:text-white'
                }`}
              >
                <GitBranch className="w-3.5 h-3.5" /> Timeline
              </button>
              <button
                type="button"
                onClick={() => setViewMode('table')}
                className={`inline-flex items-center gap-1 px-2.5 py-1 rounded text-xs font-medium ${
                  viewMode === 'table' ? 'bg-blue-600 text-white' : 'text-slate-400 hover:text-white'
                }`}
              >
                <Table2 className="w-3.5 h-3.5" /> Audit Table
              </button>
            </div>
          </div>
        }
      />

      {logsQuery.isError && (
        <ErrorBanner
          title="Unable to fetch agent execution logs"
          message={(logsQuery.error as Error).message}
          onRetry={() => logsQuery.refetch()}
        />
      )}

      {!logsQuery.isLoading && logs.length === 0 ? (
        <EmptyState
          title="No agent execution logs found"
          description="Process a video job to inspect autonomous tool selection, retry boundaries, and escalation traces."
        />
      ) : viewMode === 'timeline' ? (
        <div className="space-y-4">
          {groupedByProduct.map(({ groupKey, entries }) => {
            const finalStep = entries[entries.length - 1];
            const prodId = finalStep?.product_id;
            return (
              <section key={groupKey} className="glass-panel rounded-xl p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
                  <div className="flex items-center gap-2.5">
                    <Bot className="w-4 h-4 text-violet-400" />
                    <span className="font-mono text-sm font-semibold text-white">{groupKey}</span>
                    {finalStep && (
                      <span
                        className={`px-2.5 py-0.5 rounded-full text-[11px] font-medium border ${
                          STATE_BADGE[finalStep.state_after] || STATE_BADGE.INSPECTING
                        }`}
                      >
                        Outcome: {finalStep.state_after}
                      </span>
                    )}
                  </div>
                  {prodId && (
                    <Link
                      to={`/products/${prodId}`}
                      className="text-xs text-blue-400 hover:text-blue-300 font-medium"
                    >
                      Inspect Product #{prodId} →
                    </Link>
                  )}
                </div>

                <ol className="relative border-l border-slate-700/80 ml-2 space-y-4 pl-5">
                  {entries.map((log) => {
                    const isOpen = expandedId === log.id;
                    return (
                      <li key={log.id} className="relative">
                        <span
                          className={`absolute -left-[25px] top-1 w-2.5 h-2.5 rounded-full border ${
                            log.succeeded
                              ? 'bg-blue-500 border-blue-300'
                              : 'bg-rose-500 border-rose-300'
                          }`}
                        />
                        <div className="rounded-lg border border-slate-800 bg-[#070B14]/85 p-3.5 space-y-2 text-xs">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="flex flex-wrap items-center gap-2 font-mono">
                              <span className="text-slate-500">Exec #{log.id} · Step {log.step_index}</span>
                              <span className="px-2 py-0.5 rounded bg-slate-800 text-slate-300">
                                {log.state_before}
                              </span>
                              <ArrowRight className="w-3 h-3 text-slate-500" />
                              <span
                                className={`px-2 py-0.5 rounded border ${
                                  STATE_BADGE[log.state_after] || STATE_BADGE.INSPECTING
                                }`}
                              >
                                {log.state_after}
                              </span>
                              <span className="text-violet-300 font-semibold">
                                {log.selected_action}
                              </span>
                              <span className="text-slate-400">({log.tool_name})</span>
                            </div>

                            <div className="flex items-center gap-3 font-mono text-[11px] text-slate-400">
                              <span>retry {log.retry_number}</span>
                              <span>{log.duration_ms.toFixed(1)}ms</span>
                              {log.succeeded ? (
                                <span className="text-emerald-400 inline-flex items-center gap-1">
                                  <CheckCircle2 className="w-3 h-3" /> OK
                                </span>
                              ) : (
                                <span className="text-rose-400 inline-flex items-center gap-1">
                                  <XCircle className="w-3 h-3" /> ERR
                                </span>
                              )}
                            </div>
                          </div>

                          <p className="text-slate-300 leading-relaxed">{log.decision_reason}</p>

                          <button
                            type="button"
                            onClick={() => setExpandedId(isOpen ? null : log.id)}
                            className="inline-flex items-center gap-1 text-[11px] text-blue-400 hover:text-blue-300"
                          >
                            {isOpen ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
                            {isOpen ? 'Hide Evidence & Tool Output' : 'Inspect Evidence & Tool Output'}
                          </button>

                          {isOpen && (
                            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 pt-2 border-t border-slate-800 font-mono text-[11px] text-slate-300">
                              <div>
                                <div className="text-slate-500 mb-1">Tool Output JSON:</div>
                                <pre className="p-2.5 rounded bg-slate-900 overflow-x-auto">
                                  {JSON.stringify(log.tool_output_json, null, 2)}
                                </pre>
                              </div>
                              <div>
                                <div className="text-slate-500 mb-1">Evidence Snapshot JSON:</div>
                                <pre className="p-2.5 rounded bg-slate-900 overflow-x-auto">
                                  {JSON.stringify(log.evidence_snapshot_json, null, 2)}
                                </pre>
                              </div>
                            </div>
                          )}
                        </div>
                      </li>
                    );
                  })}
                </ol>
              </section>
            );
          })}
        </div>
      ) : (
        <div className="glass-panel rounded-xl overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-[#060A13]/70 text-slate-400 uppercase text-[11px]">
                <tr>
                  <th className="px-4 py-3 font-medium">Exec / Job / Prod</th>
                  <th className="px-4 py-3 font-medium">Step &amp; Transition</th>
                  <th className="px-4 py-3 font-medium">Action &amp; Tool</th>
                  <th className="px-4 py-3 font-medium">Reason</th>
                  <th className="px-4 py-3 font-medium">Status</th>
                  <th className="px-4 py-3 font-medium">Retries / Time</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {logs.map((log) => (
                  <React.Fragment key={log.id}>
                    <tr
                      onClick={() => setExpandedId(expandedId === log.id ? null : log.id)}
                      className="hover:bg-slate-800/35 cursor-pointer transition-colors"
                    >
                      <td className="px-4 py-3 font-mono whitespace-nowrap">
                        <span className="text-slate-500">#{log.id}</span> ·{' '}
                        <span className="text-slate-400">Job #{log.video_job_id}</span>
                        {log.product_id && (
                          <>
                            {' · '}
                            <Link
                              to={`/products/${log.product_id}`}
                              onClick={(e) => e.stopPropagation()}
                              className="text-blue-400 hover:underline"
                            >
                              Prod #{log.product_id}
                            </Link>
                          </>
                        )}
                      </td>
                      <td className="px-4 py-3 font-mono text-[11px] whitespace-nowrap">
                        <span className="text-slate-400">s{log.step_index}</span>{' '}
                        <span className="text-slate-500">{log.state_before} →</span>{' '}
                        <span className="text-blue-300">{log.state_after}</span>
                      </td>
                      <td className="px-4 py-3">
                        <div className="font-mono text-white">{log.selected_action}</div>
                        <div className="text-[11px] text-slate-400">{log.tool_name}</div>
                      </td>
                      <td className="px-4 py-3 text-slate-300 max-w-md">{log.decision_reason}</td>
                      <td className="px-4 py-3 whitespace-nowrap">
                        {log.succeeded ? (
                          <span className="inline-flex items-center gap-1 text-emerald-400 font-medium">
                            <CheckCircle2 className="w-3.5 h-3.5" /> Success
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 text-rose-400 font-medium">
                            <XCircle className="w-3.5 h-3.5" /> Failed
                          </span>
                        )}
                      </td>
                      <td className="px-4 py-3 font-mono text-slate-300 tabular-nums whitespace-nowrap">
                        r{log.retry_number} · {log.duration_ms.toFixed(1)}ms
                      </td>
                    </tr>
                    {expandedId === log.id && (
                      <tr className="bg-[#070B14]">
                        <td colSpan={6} className="px-4 py-3 text-[11px] font-mono text-slate-300">
                          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                            <div>
                              <div className="text-slate-500 mb-1">Tool Output JSON:</div>
                              <pre className="p-2 rounded bg-slate-900 overflow-x-auto">
                                {JSON.stringify(log.tool_output_json, null, 2)}
                              </pre>
                            </div>
                            <div>
                              <div className="text-slate-500 mb-1">Evidence Snapshot JSON:</div>
                              <pre className="p-2 rounded bg-slate-900 overflow-x-auto">
                                {JSON.stringify(log.evidence_snapshot_json, null, 2)}
                              </pre>
                            </div>
                          </div>
                        </td>
                      </tr>
                    )}
                  </React.Fragment>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
