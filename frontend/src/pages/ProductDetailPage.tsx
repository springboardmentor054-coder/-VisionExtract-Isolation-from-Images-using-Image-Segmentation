import React from 'react';
import { Link, useParams } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  AlertTriangle,
  ArrowLeft,
  Bot,
  CheckSquare,
  Film,
  Fingerprint,
  History,
  ScanText,
} from 'lucide-react';
import { apiClient } from '../api/client';
import { PageHeader } from '../components/DesignSystem';
import { ErrorBanner } from '../components/ErrorBanner';
import { ExtractionEvidenceGallery } from '../components/ExtractionEvidenceGallery';
import { ApprovalSourceBadge, ReviewStatusBadge, SignalMeter } from '../components/StatusBadge';

export const ProductDetailPage: React.FC = () => {
  const { productId } = useParams();
  const id = Number(productId);

  const productQuery = useQuery({
    queryKey: ['product', id],
    queryFn: () => apiClient.getProduct(id),
    enabled: Number.isFinite(id),
  });

  const obsQuery = useQuery({
    queryKey: ['product-observations', id],
    queryFn: () => apiClient.getProductObservations(id),
    enabled: Number.isFinite(id),
  });

  const attrsQuery = useQuery({
    queryKey: ['product-attributes', id],
    queryFn: () => apiClient.getProductAttributes(id),
    enabled: Number.isFinite(id),
  });

  const ocrQuery = useQuery({
    queryKey: ['product-ocr', id],
    queryFn: () => apiClient.getProductOcr(id),
    enabled: Number.isFinite(id),
  });

  const identityQuery = useQuery({
    queryKey: ['product-identity', id],
    queryFn: () => apiClient.getProductIdentity(id),
    enabled: Number.isFinite(id),
  });

  const agentQuery = useQuery({
    queryKey: ['product-agent-decisions', id],
    queryFn: () => apiClient.getProductAgentDecisions(id),
    enabled: Number.isFinite(id),
  });

  if (productQuery.isLoading) {
    return <div className="text-sm text-slate-400 py-10">Loading product intelligence record...</div>;
  }

  if (productQuery.isError || !productQuery.data) {
    return (
      <ErrorBanner
        title="Unable to load product record"
        message={(productQuery.error as Error)?.message || 'Product not found'}
        onRetry={() => productQuery.refetch()}
      />
    );
  }

  const product = productQuery.data;
  const repObservation =
    (obsQuery.data ?? []).find((o) => o.id === product.representative_observation_id) ||
    (obsQuery.data ?? []).find((o) => o.is_representative_frame) ||
    (obsQuery.data ?? [])[0] ||
    null;

  const aiInitial = product.ai_initial_attributes_json || {};
  const hasHumanCorrections =
    product.correction_history.length > 0 || product.approval_source === 'HUMAN_REVIEWER';
  const duplicateCandidates = identityQuery.data?.duplicate_candidates ?? [];

  return (
    <div className="space-y-6">
      <div>
        <Link
          to="/catalog"
          className="inline-flex items-center gap-1.5 text-xs text-slate-400 hover:text-slate-200 mb-2"
        >
          <ArrowLeft className="w-3.5 h-3.5" /> Back to Catalog
        </Link>
        <PageHeader
          title={product.canonical_name}
          badge={`Product #${product.id} · v${product.version}`}
          subtitle={`VideoJob #${product.primary_video_job_id ?? '—'} · ByteTrack IDs [${product.source_track_ids_json.join(', ')}] · ${product.observation_count} observations`}
          actions={
            <div className="flex flex-wrap items-center gap-2">
              <ReviewStatusBadge status={product.review_status} />
              <ApprovalSourceBadge source={product.approval_source} />
              {product.primary_video_job_id && (
                <Link
                  to={`/jobs/${product.primary_video_job_id}`}
                  className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border border-cyan-500/40 bg-cyan-500/15 hover:bg-cyan-500/25 text-xs font-medium text-cyan-200 shrink-0"
                >
                  <Film className="w-3.5 h-3.5" />
                  Inspect Job Video
                </Link>
              )}
              <Link
                to={`/review?product_id=${product.id}`}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-xs font-semibold text-white shrink-0"
              >
                <CheckSquare className="w-3.5 h-3.5" />
                Open in Review Workbench
              </Link>
            </div>
          }
        />
      </div>

      {product.review_reason && (
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-xs text-amber-200 flex items-start gap-2.5">
          <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
          <div>
            <span className="font-semibold text-amber-100">Review / Escalation Reason: </span>
            {product.review_reason}
          </div>
        </div>
      )}

      {/* Stage 3 & Stage 5 Extraction Evidence Gallery (Source Frame + BBox, Crop, Mask, RGBA, Gate & Compare) */}
      <ExtractionEvidenceGallery
        product={product}
        observation={repObservation}
        assets={product.assets}
        agentLogs={agentQuery.data ?? []}
      />

      {/* Attributes (AI Baseline vs Human-Verified) & Diagnostics */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <section className="lg:col-span-2 glass-panel rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-white">Catalog Attributes &amp; Provenance</h2>
            <span className="text-[11px] px-2 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700">
              {hasHumanCorrections ? 'Human-Curated Active Values' : 'AI-Extracted Values'}
            </span>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs">
            {(
              [
                ['Category', product.category, aiInitial.category],
                ['Brand', product.brand, aiInitial.brand],
                ['Size / Weight', product.size_or_weight, aiInitial.size_or_weight],
                ['Primary Color', product.primary_color, aiInitial.primary_color],
                ['Secondary Color', product.secondary_color, aiInitial.secondary_color],
                ['Barcode', product.barcode_value, aiInitial.barcode_value],
              ] as Array<[string, string, unknown]>
            ).map(([label, currentVal, aiVal]) => {
              const changedByHuman = aiVal !== undefined && String(aiVal) !== String(currentVal);
              return (
                <div key={label} className="rounded-lg border border-slate-800 bg-[#070B14] p-3">
                  <div className="text-slate-500 flex items-center justify-between">
                    <span>{label}</span>
                    {changedByHuman ? (
                      <span className="text-[10px] text-blue-300 font-medium">Human Edited</span>
                    ) : (
                      <span className="text-[10px] text-violet-300">AI</span>
                    )}
                  </div>
                  <div className="text-slate-100 font-semibold mt-1 break-words">
                    {String(currentVal || 'unknown')}
                  </div>
                  {Boolean(changedByHuman) && (
                    <div className="text-[11px] text-slate-500 mt-1">
                      AI initial: <span className="line-through">{String(aiVal)}</span>
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          {product.description && (
            <div className="rounded-lg border border-slate-800 bg-[#070B14] p-3 text-xs">
              <div className="text-slate-500 mb-1">Description</div>
              <div className="text-slate-300">{product.description}</div>
            </div>
          )}

          {(attrsQuery.data ?? []).length > 0 && (
            <div className="space-y-2 pt-2">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Evidence-Grounded Attribute Records
              </h3>
              <div className="overflow-x-auto rounded-lg border border-slate-800">
                <table className="w-full text-left text-xs">
                  <thead className="bg-[#070B14] text-slate-400">
                    <tr>
                      <th className="px-3 py-2">Attribute</th>
                      <th className="px-3 py-2">Value</th>
                      <th className="px-3 py-2">Method</th>
                      <th className="px-3 py-2">Signal</th>
                      <th className="px-3 py-2">Conflict</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {(attrsQuery.data ?? []).map((attr) => (
                      <tr key={attr.id}>
                        <td className="px-3 py-2 font-mono text-slate-300">{attr.attribute_name}</td>
                        <td className="px-3 py-2 text-white">{attr.attribute_value}</td>
                        <td className="px-3 py-2 text-slate-400">{attr.extraction_method}</td>
                        <td className="px-3 py-2 font-mono text-slate-300 tabular-nums">
                          {attr.confidence_score.toFixed(2)}
                        </td>
                        <td className="px-3 py-2">
                          {attr.has_conflict ? (
                            <span className="text-rose-400 font-medium">Conflict Flagged</span>
                          ) : (
                            <span className="text-slate-500">Clean</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </section>

        {/* Quality Diagnostics & Identity Signals */}
        <section className="glass-panel rounded-xl p-5 space-y-4">
          <div className="flex items-center gap-2">
            <Fingerprint className="w-4 h-4 text-violet-400" />
            <h2 className="text-sm font-semibold text-white">Quality &amp; Identity Signals</h2>
          </div>

          <div className="space-y-3">
            <SignalMeter label="Heuristic Pipeline Score" value={product.overall_confidence} />
            <SignalMeter
              label={product.is_verified_identity ? 'Verified Identity Confidence' : 'Track Visual Cohesion (Unverified)'}
              value={product.identity_confidence}
            />
            {typeof (product.identity_evidence_json as Record<string, unknown> | undefined)?.product_identity_confidence === 'number' && (
              <SignalMeter
                label="Evidence Identity Confidence"
                value={Number((product.identity_evidence_json as Record<string, unknown>).product_identity_confidence)}
              />
            )}
            <SignalMeter label="Segmentation Agreement IoU" value={product.segmentation_quality_score} />
            <SignalMeter label="OCR Signal Score" value={product.ocr_confidence} />
          </div>

          {identityQuery.data && (
            <div className="rounded-lg border border-slate-800 bg-[#070B14] p-3 text-xs space-y-1.5">
              <div className="flex justify-between">
                <span className="text-slate-400">Identity Evidence</span>
                <span className={identityQuery.data.is_verified_identity ? 'text-emerald-400' : 'text-amber-300'}>
                  {identityQuery.data.is_verified_identity ? 'Evidence Grounded' : 'Unverified Candidate'}
                </span>
              </div>
              <div className="flex justify-between font-mono">
                <span className="text-slate-400">Embedding Vector</span>
                <span className="text-slate-200">{identityQuery.data.visual_embedding_dim}-D</span>
              </div>
              <div className="flex justify-between font-mono">
                <span className="text-slate-400">Color Histogram</span>
                <span className="text-slate-200">{identityQuery.data.color_histogram_dim}-bin</span>
              </div>
              <div className="flex justify-between font-mono">
                <span className="text-slate-400">Duplicate Links</span>
                <span className="text-slate-200">{duplicateCandidates.length}</span>
              </div>
            </div>
          )}

          {(() => {
            const ev = (product.identity_evidence_json ?? {}) as Record<string, unknown>;
            const rawDetCls = typeof ev.raw_detector_class === 'string' ? ev.raw_detector_class : null;
            const rawDetConf = typeof ev.raw_detector_confidence === 'number' ? ev.raw_detector_confidence : null;
            const detSource = typeof ev.detector_source === 'string' ? ev.detector_source : null;
            const idStatus = typeof ev.product_identity_status === 'string' ? ev.product_identity_status : null;
            const visRec = (ev.visual_recognition && typeof ev.visual_recognition === 'object'
              ? ev.visual_recognition
              : null) as Record<string, unknown> | null;
            const top3 = Array.isArray(visRec?.top3_candidates)
              ? (visRec.top3_candidates as Array<{ label: string; similarity: number }>)
              : [];

            if (!rawDetCls && !visRec) return null;
            return (
              <div className="rounded-lg border border-slate-800 bg-[#070B14] p-3 text-xs space-y-2">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                  Recognition Provenance
                </div>
                {rawDetCls && (
                  <div className="flex justify-between font-mono">
                    <span className="text-slate-400">Raw Detector</span>
                    <span className="text-slate-200">
                      {rawDetCls}
                      {rawDetConf !== null ? ` (${(rawDetConf * 100).toFixed(1)}%)` : ''}
                    </span>
                  </div>
                )}
                {detSource && (
                  <div className="flex justify-between font-mono">
                    <span className="text-slate-400">Detector Source</span>
                    <span className="text-slate-300">{detSource}</span>
                  </div>
                )}
                {idStatus && (
                  <div className="flex justify-between font-mono">
                    <span className="text-slate-400">Identity Status</span>
                    <span className="text-amber-300">{idStatus}</span>
                  </div>
                )}
                {visRec && Boolean(visRec.available) && (
                  <div className="pt-1.5 border-t border-slate-800 space-y-1">
                    <div className="flex justify-between font-mono">
                      <span className="text-slate-400">Visual Recognizer</span>
                      <span className="text-violet-300">
                        {String(visRec.accepted_category || 'uncertain')} ({String(visRec.device || 'cpu')})
                      </span>
                    </div>
                    {typeof visRec.effective_margin === 'number' && (
                      <div className="flex justify-between font-mono text-[11px]">
                        <span className="text-slate-500">Top-1 Margin</span>
                        <span className="text-slate-300">+{Number(visRec.effective_margin).toFixed(4)}</span>
                      </div>
                    )}
                    {top3.length > 0 && (
                      <div className="space-y-0.5 pt-1">
                        <div className="text-[10px] uppercase text-slate-500">CLIP Top-3 Candidates</div>
                        {top3.map((c, idx) => (
                          <div key={`${c.label}-${idx}`} className="flex justify-between font-mono text-[11px]">
                            <span className="text-slate-300">{c.label}</span>
                            <span className="text-slate-400">{Number(c.similarity).toFixed(4)}</span>
                          </div>
                        ))}
                      </div>
                    )}
                    {typeof visRec.uncertainty_reason === 'string' && visRec.uncertainty_reason && (
                      <div className="text-[11px] text-amber-300/90 pt-1">{visRec.uncertainty_reason}</div>
                    )}
                  </div>
                )}
              </div>
            );
          })()}

          {duplicateCandidates.length > 0 && (
            <div className="space-y-2 pt-1">
              <div className="flex items-center justify-between">
                <div className="text-xs font-semibold text-slate-300">Linked Duplicate Candidates</div>
                <Link to="/review" className="text-[11px] text-[#D4FF00] hover:underline font-mono">
                  Resolve in Review →
                </Link>
              </div>
              {duplicateCandidates.map((d) => {
                const peerId = d.product_a_id === product.id ? d.product_b_id : d.product_a_id;
                return (
                  <div
                    key={d.id}
                    className="rounded-lg border border-slate-800 bg-[#070B14] p-2.5 text-[11px] space-y-1"
                  >
                    <div className="flex justify-between font-mono text-white">
                      <span>
                        P#{d.product_a_id} ↔{' '}
                        {peerId ? (
                          <Link to={`/products/${peerId}`} className="text-sky-300 hover:underline">
                            P#{peerId}
                          </Link>
                        ) : (
                          `P#${d.product_b_id}`
                        )}
                      </span>
                      <span>sim {d.composite_similarity.toFixed(2)}</span>
                    </div>
                    <div className="text-slate-400">
                      {d.resolution_action ? `Resolved: ${d.resolution_action}` : d.decision}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>
      </div>

      {/* OCR Evidence & Agent Decision Timeline */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="glass-panel rounded-xl p-5 space-y-3">
          <div className="flex items-center gap-2">
            <ScanText className="w-4 h-4 text-blue-400" />
            <h2 className="text-sm font-semibold text-white">OCR Text Evidence ({ocrQuery.data?.length ?? 0})</h2>
          </div>
          {(ocrQuery.data ?? []).length === 0 ? (
            <p className="text-xs text-slate-500 py-4">No EasyOCR detections persisted for this product.</p>
          ) : (
            <div className="space-y-2 max-h-64 overflow-y-auto">
              {(ocrQuery.data ?? []).map((rec) => (
                <div
                  key={rec.id}
                  className="rounded-lg border border-slate-800 bg-[#070B14] p-3 flex items-center justify-between gap-3 text-xs"
                >
                  <div>
                    <div className="font-mono text-white font-medium">{rec.raw_text}</div>
                    <div className="text-[11px] text-slate-400">
                      Obs #{rec.observation_id} · Normalized: {rec.normalized_text}
                      {rec.is_barcode ? ' · Barcode' : ''}
                    </div>
                  </div>
                  <span className="font-mono text-emerald-300 shrink-0 tabular-nums">
                    {rec.confidence.toFixed(2)}
                  </span>
                </div>
              ))}
            </div>
          )}
        </section>

        <section className="glass-panel rounded-xl p-5 space-y-3">
          <div className="flex items-center gap-2">
            <Bot className="w-4 h-4 text-violet-400" />
            <h2 className="text-sm font-semibold text-white">
              Agent Execution History ({agentQuery.data?.length ?? 0})
            </h2>
          </div>
          {(agentQuery.data ?? []).length === 0 ? (
            <p className="text-xs text-slate-500 py-4">No autonomous agent steps recorded for this product.</p>
          ) : (
            <div className="space-y-2 max-h-64 overflow-y-auto">
              {(agentQuery.data ?? []).map((step) => (
                <div
                  key={step.id}
                  className="rounded-lg border border-slate-800 bg-[#070B14] p-3 text-xs space-y-1"
                >
                  <div className="flex items-center justify-between font-mono">
                    <span className="text-blue-300">
                      Step {step.step_index}: {step.selected_action}
                    </span>
                    <span className={step.succeeded ? 'text-emerald-400' : 'text-rose-400'}>
                      {step.state_after} ({step.duration_ms.toFixed(1)}ms)
                    </span>
                  </div>
                  <p className="text-slate-400">{step.decision_reason}</p>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>

      {/* Video Observations Table */}
      <section className="glass-panel rounded-xl overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-800 flex items-center justify-between">
          <h2 className="text-sm font-semibold text-white">
            Video Observations ({obsQuery.data?.length ?? 0})
          </h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-[#060A13]/70 text-slate-400 uppercase text-[11px]">
              <tr>
                <th className="px-4 py-2.5">Obs</th>
                <th className="px-4 py-2.5">Frame / Time</th>
                <th className="px-4 py-2.5">Track ID</th>
                <th className="px-4 py-2.5">Class / Det</th>
                <th className="px-4 py-2.5">Sharpness / Visibility</th>
                <th className="px-4 py-2.5">Mask IoU</th>
                <th className="px-4 py-2.5">Representative</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70 font-mono">
              {(obsQuery.data ?? []).map((o) => (
                <tr key={o.id} className="hover:bg-slate-800/30">
                  <td className="px-4 py-2.5 text-slate-300">#{o.id}</td>
                  <td className="px-4 py-2.5 text-slate-300">
                    f{o.frame_index} ({o.timestamp_sec.toFixed(2)}s)
                  </td>
                  <td className="px-4 py-2.5 text-slate-300">{o.track_id ?? '—'}</td>
                  <td className="px-4 py-2.5 text-slate-200">
                    {o.coco_class_name} ({o.detection_confidence.toFixed(2)})
                  </td>
                  <td className="px-4 py-2.5 text-slate-300">
                    {o.sharpness_score.toFixed(2)} / {o.visibility_score.toFixed(2)}
                  </td>
                  <td className="px-4 py-2.5 text-slate-300">
                    {o.segmentation_iou_agreement !== null
                      ? o.segmentation_iou_agreement.toFixed(2)
                      : '—'}
                  </td>
                  <td className="px-4 py-2.5">
                    {o.is_representative_frame ? (
                      <span className="text-emerald-400">Primary</span>
                    ) : (
                      <span className="text-slate-500">Frame</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Correction History */}
      {product.correction_history.length > 0 && (
        <section className="glass-panel rounded-xl p-5 space-y-3">
          <div className="flex items-center gap-2">
            <History className="w-4 h-4 text-blue-400" />
            <h2 className="text-sm font-semibold text-white">Audit &amp; Correction History</h2>
          </div>
          <div className="space-y-2">
            {product.correction_history.map((h) => (
              <div
                key={h.id}
                className="rounded-lg border border-slate-800 bg-[#070B14] p-3 text-xs flex flex-col sm:flex-row sm:items-center justify-between gap-2"
              >
                <div>
                  <span className="font-mono text-blue-300">{h.field_name}</span>:{' '}
                  <span className="text-slate-400">{h.previous_value ?? '—'}</span> →{' '}
                  <span className="text-white font-medium">{h.new_value ?? '—'}</span>
                  {h.correction_reason && (
                    <span className="text-slate-400"> · Reason: {h.correction_reason}</span>
                  )}
                </div>
                <span className="text-[11px] font-mono text-slate-400">
                  by {h.corrected_by}
                </span>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
};
