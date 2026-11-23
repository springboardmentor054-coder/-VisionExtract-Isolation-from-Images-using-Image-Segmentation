import React, { useMemo, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  AlertTriangle,
  ArrowRight,
  Bot,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  GitBranch,
  ShieldCheck,
  Table2,
  Wrench,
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

  const statusQuery = useQuery({
    queryKey: ['agent-status'],
    queryFn: async () => {
      try {
        return await apiClient.getAgentStatus();
      } catch {
        return null;
      }
    },
    staleTime: 15000,
  });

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
  const agentStatus = statusQuery.data;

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

  const activeModeLabel = agentStatus?.agent_mode || 'policy';
  const activeProviderLabel = agentStatus?.provider || 'deterministic_policy';
  const activeModelLabel = agentStatus?.model_name || 'deterministic-policy-fsm-v4';

  return (
    <div className="space-y-6">
      <PageHeader
        title="Agent Decision Explorer"
        badge={activeModeLabel === 'policy' ? 'Policy-Driven FSM' : `Tool-Calling Agent (${activeModeLabel})`}
        subtitle="Inspect persisted finite-state transitions, schema-validated tool executions, supporting quality/OCR evidence references, provider fallback events, and terminal accept or escalation rationales from agent_execution_logs."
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

      <div className="glass-panel rounded-xl p-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
        <div className="rounded-lg border border-slate-800 bg-[#070B14]/80 p-3 space-y-1">
          <div className="flex items-center gap-1.5 text-slate-400">
            <Bot className="w-3.5 h-3.5 text-violet-400" />
            <span>Active Agent Mode</span>
          </div>
          <div className="font-mono text-sm font-semibold text-white">
            Mode: {activeModeLabel}
          </div>
          <div className="text-[11px] text-slate-400">
            Fallback: {agentStatus?.fallback_mode || 'policy'} (auto-recovery enabled)
          </div>
        </div>

        <div className="rounded-lg border border-slate-800 bg-[#070B14]/80 p-3 space-y-1">
          <div className="flex items-center gap-1.5 text-slate-400">
            <Cpu className="w-3.5 h-3.5 text-sky-400" />
            <span>Provider &amp; Model</span>
          </div>
          <div className="font-mono text-sm font-semibold text-sky-300 truncate">
            {activeProviderLabel} · {activeModelLabel}
          </div>
          <div className="text-[11px] text-slate-400">
            Timeout: {agentStatus?.provider_timeout_sec ?? 6.0}s · Max Steps: {agentStatus?.max_steps_per_product ?? 6}
          </div>
        </div>

        <div className="rounded-lg border border-slate-800 bg-[#070B14]/80 p-3 space-y-1">
          <div className="flex items-center gap-1.5 text-slate-400">
            <Wrench className="w-3.5 h-3.5 text-emerald-400" />
            <span>Schema-Validated Tools</span>
          </div>
          <div className="font-mono text-sm font-semibold text-emerald-300">
            {agentStatus?.tools?.length ?? 8} Registered Tools
          </div>
          <div className="text-[11px] text-slate-400 truncate">
            Max tool calls/product: {agentStatus?.max_tool_calls_per_product ?? 6}
          </div>
        </div>

        <div className="rounded-lg border border-slate-800 bg-[#070B14]/80 p-3 space-y-1">
          <div className="flex items-center gap-1.5 text-slate-400">
            <ShieldCheck className="w-3.5 h-3.5 text-amber-400" />
            <span>Evidence &amp; Safety Guards</span>
          </div>
          <div className="font-mono text-sm font-semibold text-amber-300">
            Zero-Hallucination Gate
          </div>
          <div className="text-[11px] text-slate-400">
            OCR token grounding · GS1 check · Adversarial OCR block
          </div>
        </div>
      </div>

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
                    const snap = (log.evidence_snapshot_json || {}) as Record<string, unknown>;
                    const providerUsed = typeof snap.provider_used === 'string' ? snap.provider_used : null;
                    const modelName = typeof snap.model_name === 'string' ? snap.model_name : null;
                    const fallbackTriggered =
                      Boolean(snap.fallback_triggered) || log.selected_action === 'fallback_to_policy';
                    const decisionConf =
                      typeof snap.decision_confidence === 'number'
                        ? snap.decision_confidence
                        : typeof snap.identity_confidence === 'number'
                        ? snap.identity_confidence
                        : null;
                    const merchClass =
                      typeof snap.merchandise_classification === 'string'
                        ? snap.merchandise_classification
                        : null;
                    const advDetected = Boolean(snap.adversarial_ocr_detected);
                    const evRefs = (snap.evidence_references || {}) as {
                      observation_ids?: number[];
                      ocr_tokens?: string[];
                    };
                    const obsIds = Array.isArray(evRefs.observation_ids) ? evRefs.observation_ids : [];
                    const ocrTokens = Array.isArray(evRefs.ocr_tokens) ? evRefs.ocr_tokens : [];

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
                              {providerUsed && (
                                <span className="px-2 py-0.5 rounded bg-slate-800/90 text-sky-300 border border-sky-500/25 text-[11px]">
                                  {providerUsed}{modelName ? ` · ${modelName}` : ''}
                                </span>
                              )}
                              {fallbackTriggered && (
                                <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-amber-500/15 text-amber-300 border border-amber-500/35 text-[11px]">
                                  <AlertTriangle className="w-3 h-3" /> Fallback → Policy
                                </span>
                              )}
                              {advDetected && (
                                <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-rose-500/15 text-rose-300 border border-rose-500/35 text-[11px]">
                                  <AlertTriangle className="w-3 h-3" /> Adversarial OCR Blocked
                                </span>
                              )}
                            </div>

                            <div className="flex items-center gap-3 font-mono text-[11px] text-slate-400">
                              {decisionConf !== null && (
                                <span className="text-sky-300">conf {(decisionConf * 100).toFixed(0)}%</span>
                              )}
                              {merchClass && (
                                <span className="text-slate-300">{merchClass}</span>
                              )}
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

                          {(obsIds.length > 0 || ocrTokens.length > 0) && (
                            <div className="flex flex-wrap items-center gap-2 pt-1 font-mono text-[11px] text-slate-400">
                              {obsIds.length > 0 && (
                                <span className="px-2 py-0.5 rounded bg-slate-900 border border-slate-800 text-slate-300">
                                  Evidence Obs: #{obsIds.join(', #')}
                                </span>
                              )}
                              {ocrTokens.length > 0 && (
                                <span className="px-2 py-0.5 rounded bg-slate-900 border border-slate-800 text-emerald-300">
                                  OCR Evidence: {ocrTokens.slice(0, 6).join(' | ')}
                                </span>
                              )}
                            </div>
                          )}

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
