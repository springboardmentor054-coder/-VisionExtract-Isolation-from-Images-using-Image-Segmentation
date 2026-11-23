import React, { useEffect, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  AlertTriangle,
  Check,
  GitMerge,
  History,
  Keyboard,
  RefreshCw,
  Save,
  ScanText,
  ShieldAlert,
  Split,
  XCircle,
} from 'lucide-react';
import { ApiError, apiClient } from '../api/client';
import { AssetImage } from '../components/AssetImage';
import { ConfirmDialog, PageHeader } from '../components/DesignSystem';
import { EmptyState } from '../components/EmptyState';
import { ErrorBanner } from '../components/ErrorBanner';
import { ApprovalSourceBadge, ReviewStatusBadge, SignalMeter } from '../components/StatusBadge';
import { useToast } from '../components/ToastContext';
import { useReviewerSession } from '../context/ReviewerSessionContext';
import type { DuplicateCandidate, Product } from '../types/api';

const DuplicateComparisonCard: React.FC<{
  dup: DuplicateCandidate;
  busy: boolean;
  onKeepSeparate: (dup: DuplicateCandidate) => void;
  onRequestMerge: (dup: DuplicateCandidate) => void;
}> = ({ dup, busy, onKeepSeparate, onRequestMerge }) => {
  const prodAQuery = useQuery({
    queryKey: ['product', dup.product_a_id],
    queryFn: () => apiClient.getProduct(dup.product_a_id!),
    enabled: dup.product_a_id !== null,
  });
  const prodBQuery = useQuery({
    queryKey: ['product', dup.product_b_id],
    queryFn: () => apiClient.getProduct(dup.product_b_id!),
    enabled: dup.product_b_id !== null,
  });

  const pickRgba = (p?: Product) =>
    p?.assets.find((a) => a.asset_type === 'RGBA_CUTOUT' && a.is_primary)?.id ||
    p?.assets.find((a) => a.asset_type === 'RGBA_CUTOUT')?.id ||
    p?.assets[0]?.id;

  const ev = (dup.evidence_json ?? {}) as Record<string, unknown>;
  const simultaneousOverlap = Boolean(ev.simultaneous_frame_overlap);
  const cannotLink = Boolean(ev.cannot_link);
  const cooccurringDisjoint =
    typeof ev.cooccurring_disjoint_frames === 'number' ? ev.cooccurring_disjoint_frames : 0;
  const bothHaveOcr = Boolean(ev.both_have_ocr);
  const catCompat = String(
    ev.category_compatibility ||
      (ev.category_a && ev.category_a === ev.category_b ? 'EXACT_MATCH' : 'COMPATIBLE_PROXY')
  );
  const vetoReasons = Array.isArray(ev.veto_reasons) ? (ev.veto_reasons as string[]) : [];

  return (
    <div
      className="rounded-lg border border-[#222228] bg-[#0C0C0F] p-4 space-y-3 text-xs"
      data-testid={`duplicate-card-${dup.id}`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="font-mono text-white font-semibold">
          Candidate #{dup.id}: Track #{dup.track_a_id ?? '—'} (Prod #{dup.product_a_id}) ↔ Track #
          {dup.track_b_id ?? '—'} (Prod #{dup.product_b_id})
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          {cannotLink && (
            <span className="px-2 py-0.5 rounded-sm font-mono text-[10px] uppercase bg-rose-500/15 border border-rose-500/35 text-rose-300">
              Cannot-Link ({cooccurringDisjoint} frames)
            </span>
          )}
          <span
            className={`px-2 py-0.5 rounded-sm font-mono text-[10px] uppercase border ${
              dup.decision === 'AUTO_MERGED'
                ? 'bg-emerald-500/15 border-emerald-500/30 text-emerald-300'
                : 'bg-amber-500/15 border-amber-500/30 text-amber-300'
            }`}
          >
            Decision: {dup.decision}
          </span>
        </div>
      </div>

      {/* Multi-modal Identity Evidence Breakdown */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px] font-mono bg-[#0D1322] border border-slate-800/80 rounded-lg p-2.5">
        <div>
          <span className="text-slate-400">Visual Emb / Color</span>
          <div className="text-white font-semibold">
            {dup.embedding_similarity.toFixed(2)} / {dup.color_similarity.toFixed(2)}
          </div>
        </div>
        <div>
          <span className="text-slate-400">OCR Agreement</span>
          <div className="text-white font-semibold">
            {bothHaveOcr ? dup.ocr_similarity.toFixed(2) : 'No shared OCR'}
          </div>
        </div>
        <div>
          <span className="text-slate-400">Category Compat</span>
          <div className="text-cyan-300 font-semibold">{catCompat}</div>
        </div>
        <div>
          <span className="text-slate-400">Temporal Overlap</span>
          <div className={simultaneousOverlap ? 'text-rose-300 font-semibold' : 'text-emerald-300 font-semibold'}>
            {simultaneousOverlap ? 'Simultaneous frames' : 'Disjoint frames'}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
        {[
          { id: dup.product_a_id, data: prodAQuery.data, trackId: dup.track_a_id, role: 'Primary Candidate A' },
          { id: dup.product_b_id, data: prodBQuery.data, trackId: dup.track_b_id, role: 'Secondary Candidate B' },
        ].map(({ id, data, trackId, role }) => (
          <div key={String(role)} className="rounded-lg border border-slate-800 bg-[#0D1322] p-2.5 flex items-center gap-3">
            <AssetImage
              assetId={pickRgba(data)}
              alt={data?.canonical_name || `Product ${id}`}
              checkerboard
              className="w-16 h-16 shrink-0"
            />
            <div className="min-w-0">
              <div className="text-[10px] font-mono text-slate-400">
                {role} (Prod #{id} · Track #{trackId ?? '—'})
              </div>
              <div className="font-semibold text-white truncate">
                {data?.canonical_name || 'Loading...'}
              </div>
              <div className="text-[11px] text-slate-400 truncate">
                {data?.category} · Brand: {data?.brand}
              </div>
            </div>
          </div>
        ))}
      </div>

      {(dup.reason || vetoReasons.length > 0) && (
        <div className="text-amber-300/90 bg-amber-500/5 border border-amber-500/20 rounded-lg px-2.5 py-1.5">
          <span className="font-semibold text-amber-200">Conflicting / Veto Evidence: </span>
          {dup.reason || vetoReasons.join('; ')}
        </div>
      )}

      <div className="flex flex-wrap justify-end gap-2 pt-1">
        <button
          type="button"
          disabled={busy}
          onClick={() => onKeepSeparate(dup)}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-700 hover:bg-slate-800 text-slate-200"
        >
          <Split className="w-3.5 h-3.5" />
          Keep Separate
        </button>
        <button
          type="button"
          disabled={busy || !dup.product_a_id}
          onClick={() => onRequestMerge(dup)}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-violet-600 hover:bg-violet-500 text-white font-semibold"
        >
          <GitMerge className="w-3.5 h-3.5" />
          Merge into #{dup.product_a_id}
        </button>
      </div>
    </div>
  );
};

export const ReviewWorkbenchPage: React.FC = () => {
  const queryClient = useQueryClient();
  const { pushToast } = useToast();
  const [searchParams] = useSearchParams();
  const requestedProductId = searchParams.get('product_id')
    ? Number(searchParams.get('product_id'))
    : null;

  const { operatorLabel } = useReviewerSession();

  const healthQuery = useQuery({
    queryKey: ['system-health'],
    queryFn: apiClient.getSystemHealth,
  });

  const queueQuery = useQuery({
    queryKey: ['review-pending'],
    queryFn: () => apiClient.getPendingReviewQueue(50, 0),
  });

  const [selectedProductId, setSelectedProductId] = useState<number | null>(requestedProductId);
  const [conflictMessage, setConflictMessage] = useState<string | null>(null);
  const [actionSuccess, setActionSuccess] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [confirmRejectOpen, setConfirmRejectOpen] = useState(false);
  const [confirmMergeDup, setConfirmMergeDup] = useState<DuplicateCandidate | null>(null);

  const [formState, setFormState] = useState({
    canonical_name: '',
    category: '',
    brand: '',
    primary_color: '',
    secondary_color: '',
    size_or_weight: '',
    variant: '',
    barcode_value: '',
    description: '',
    correction_reason: 'Human verification in Review Workbench',
  });
  const [decisionReason, setDecisionReason] = useState('Human quality and attribute review');

  const directProductQuery = useQuery({
    queryKey: ['product', selectedProductId],
    queryFn: () => apiClient.getProduct(selectedProductId!),
    enabled: selectedProductId !== null,
  });

  const productOcrQuery = useQuery({
    queryKey: ['product-ocr', selectedProductId],
    queryFn: () => apiClient.getProductOcr(selectedProductId!),
    enabled: selectedProductId !== null,
  });

  const pendingProducts = queueQuery.data?.products ?? [];
  const pendingDuplicates = queueQuery.data?.duplicate_candidates ?? [];

  useEffect(() => {
    if (requestedProductId) {
      setSelectedProductId(requestedProductId);
    } else if (selectedProductId === null && pendingProducts.length > 0) {
      setSelectedProductId(pendingProducts[0].id);
    }
  }, [requestedProductId, pendingProducts, selectedProductId]);

  const activeProduct: Product | undefined =
    directProductQuery.data || pendingProducts.find((p) => p.id === selectedProductId);

  useEffect(() => {
    if (activeProduct) {
      setFormState((prev) => ({
        ...prev,
        canonical_name: activeProduct.canonical_name,
        category: activeProduct.category,
        brand: activeProduct.brand,
        primary_color: activeProduct.primary_color,
        secondary_color: activeProduct.secondary_color,
        size_or_weight: activeProduct.size_or_weight,
        variant: activeProduct.variant || 'unknown',
        barcode_value: activeProduct.barcode_value,
        description: activeProduct.description,
      }));
    }
  }, [activeProduct]);

  const handleMutationError = (err: unknown) => {
    setActionSuccess(null);
    setConfirmRejectOpen(false);
    setConfirmMergeDup(null);
    if (err instanceof ApiError && err.status === 409) {
      setConflictMessage(
        `Concurrency conflict (HTTP 409): ${err.detail} Reloading latest product state so no changes are silently overwritten.`
      );
      pushToast({
        title: 'HTTP 409 Version Conflict Detected',
        description: 'Another reviewer updated this product. Refresh before saving again.',
        tone: 'warning',
      });
      if (activeProduct) {
        queryClient.invalidateQueries({ queryKey: ['product', activeProduct.id] });
      }
      queryClient.invalidateQueries({ queryKey: ['review-pending'] });
    } else {
      const msg = (err as Error).message || 'Action failed';
      setActionError(msg);
      pushToast({ title: 'Review action failed', description: msg, tone: 'error' });
    }
  };

  const refreshAfterMutation = (productId: number) => {
    setConflictMessage(null);
    setActionError(null);
    queryClient.invalidateQueries({ queryKey: ['product', productId] });
    queryClient.invalidateQueries({ queryKey: ['review-pending'] });
    queryClient.invalidateQueries({ queryKey: ['products-paged'] });
    queryClient.invalidateQueries({ queryKey: ['system-metrics'] });
  };

  const saveAttributesMutation = useMutation({
    mutationFn: (product: Product) =>
      apiClient.correctProductAttributes(product.id, {
        ...formState,
        corrected_by: operatorLabel,
        expected_version: product.version,
      }),
    onSuccess: (updated) => {
      const msg = `Saved attribute corrections for Product #${updated.id} (now v${updated.version}). AI initial values preserved.`;
      setActionSuccess(msg);
      pushToast({ title: 'Corrections saved', description: `Product #${updated.id} → v${updated.version}`, tone: 'success' });
      refreshAfterMutation(updated.id);
    },
    onError: handleMutationError,
  });

  const approveMutation = useMutation({
    mutationFn: (product: Product) =>
      apiClient.approveProduct(product.id, {
        reviewer: operatorLabel,
        reason: decisionReason || 'Approved by human reviewer',
        expected_version: product.version,
      }),
    onSuccess: (updated) => {
      const msg = `Approved Product #${updated.id} with HUMAN_REVIEWER attribution (v${updated.version}).`;
      setActionSuccess(msg);
      pushToast({ title: `Approved Product #${updated.id}`, tone: 'success' });
      refreshAfterMutation(updated.id);
    },
    onError: handleMutationError,
  });

  const rejectMutation = useMutation({
    mutationFn: (product: Product) =>
      apiClient.rejectProduct(product.id, {
        reviewer: operatorLabel,
        reason: decisionReason || 'Rejected during human review',
        expected_version: product.version,
      }),
    onSuccess: (updated) => {
      setConfirmRejectOpen(false);
      const msg = `Rejected Product #${updated.id}. All underlying observations and assets remain preserved.`;
      setActionSuccess(msg);
      pushToast({ title: `Rejected Product #${updated.id}`, tone: 'warning' });
      refreshAfterMutation(updated.id);
    },
    onError: handleMutationError,
  });

  const duplicateMutation = useMutation({
    mutationFn: (vars: { dup: DuplicateCandidate; action: 'MERGE' | 'KEEP_SEPARATE'; primaryId?: number }) =>
      apiClient.resolveDuplicate(vars.dup.id, {
        action: vars.action,
        primary_product_id: vars.primaryId,
        resolved_by: operatorLabel,
        reason: `Resolved as ${vars.action} in Review Workbench`,
      }),
    onSuccess: (resolved) => {
      setConfirmMergeDup(null);
      setActionError(null);
      setConflictMessage(null);
      const msg = `Duplicate candidate #${resolved.id} resolved (${resolved.resolution_action}).`;
      setActionSuccess(msg);
      pushToast({ title: msg, tone: 'success' });
      queryClient.invalidateQueries({ queryKey: ['review-pending'] });
      queryClient.invalidateQueries({ queryKey: ['products-paged'] });
      queryClient.invalidateQueries({ queryKey: ['system-metrics'] });
    },
    onError: handleMutationError,
  });

  // Keyboard shortcuts for rapid review throughput: Alt+S save, Alt+A approve, Alt+R reject dialog
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (!e.altKey || !activeProduct) return;
      const key = e.key.toLowerCase();
      if (key === 's') {
        e.preventDefault();
        saveAttributesMutation.mutate(activeProduct);
      } else if (key === 'a') {
        e.preventDefault();
        approveMutation.mutate(activeProduct);
      } else if (key === 'r') {
        e.preventDefault();
        setConfirmRejectOpen(true);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [activeProduct]); // eslint-disable-line react-hooks/exhaustive-deps

  const rgbaAsset = activeProduct
    ? activeProduct.assets.find((a) => a.asset_type === 'RGBA_CUTOUT' && a.is_primary) ||
      activeProduct.assets.find((a) => a.asset_type === 'RGBA_CUTOUT')
    : undefined;
  const cropAsset = activeProduct
    ? activeProduct.assets.find((a) => a.asset_type === 'ORIGINAL_CROP' && a.is_primary) ||
      activeProduct.assets.find((a) => a.asset_type === 'ORIGINAL_CROP')
    : undefined;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Human Review Workbench"
        badge={`${queueQuery.data?.pending_products_count ?? 0} Pending · ${queueQuery.data?.pending_duplicates_count ?? 0} Dups`}
        subtitle="Inspect escalated products side-by-side, verify OCR evidence, edit attributes with HTTP 409 concurrency safety, and resolve duplicate candidates."
        actions={
          <div className="hidden sm:inline-flex items-center gap-2 px-3 py-1.5 rounded-lg border border-slate-800 bg-[#0D1322] text-[11px] font-mono text-slate-400">
            <Keyboard className="w-3.5 h-3.5 text-blue-400" />
            <span>Alt+S Save · Alt+A Approve · Alt+R Reject</span>
          </div>
        }
      />

      {/* Reviewer Security Disclosure */}
      <div className="glass-panel rounded-xl px-4 py-3 flex items-start gap-2.5 text-xs">
        <ShieldAlert
          className={`w-4 h-4 shrink-0 mt-0.5 ${
            healthQuery.data?.review_auth_enforced ? 'text-emerald-400' : 'text-amber-400'
          }`}
        />
        <div className="text-slate-300">
          {healthQuery.data?.review_auth_enforced ? (
            <span>
              <strong className="text-emerald-300">Token / HttpOnly Cookie Auth Active:</strong>{' '}
              Mutating review endpoints validate authenticated sessions + CSRF headers. Active
              operator: <strong className="text-white">{operatorLabel}</strong>.
            </span>
          ) : (
            <span>
              <strong className="text-amber-300">Unauthenticated Local Audit Mode:</strong> Actions
              record local label <code className="font-mono text-white">{operatorLabel}</code> without
              cryptographic identity verification. Configure{' '}
              <code className="font-mono">VISIONEXTRACT_API_AUTH_TOKEN</code> before network exposure.
            </span>
          )}
        </div>
      </div>

      {conflictMessage && (
        <div
          role="alert"
          className="rounded-xl border border-amber-500/40 bg-amber-500/15 px-4 py-3 text-xs text-amber-100 flex flex-col sm:flex-row sm:items-center justify-between gap-3"
        >
          <div className="flex items-start gap-2.5">
            <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
            <div>{conflictMessage}</div>
          </div>
          {activeProduct && (
            <button
              type="button"
              onClick={() => {
                setConflictMessage(null);
                directProductQuery.refetch();
                queueQuery.refetch();
              }}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-amber-500/25 hover:bg-amber-500/35 border border-amber-400/40 text-amber-100 font-semibold shrink-0"
            >
              <RefreshCw className="w-3.5 h-3.5" /> Refresh Latest Record
            </button>
          )}
        </div>
      )}

      {actionError && <ErrorBanner message={actionError} />}
      {actionSuccess && (
        <div
          role="status"
          className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-200"
        >
          {actionSuccess}
        </div>
      )}
      {queueQuery.isError && (
        <ErrorBanner
          title="Unable to load pending review queue"
          message={(queueQuery.error as Error).message}
          onRetry={() => queueQuery.refetch()}
        />
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left Queue List */}
        <aside className="lg:col-span-4 glass-panel rounded-xl p-4 space-y-3 h-fit">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Pending Review Queue ({pendingProducts.length})
          </h2>
          {pendingProducts.length === 0 ? (
            <EmptyState
              title="Queue is clear"
              description="All extracted products have been reviewed or accepted by the agent."
            />
          ) : (
            <div className="space-y-2 max-h-[560px] overflow-y-auto pr-1">
              {pendingProducts.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => {
                    setConflictMessage(null);
                    setActionError(null);
                    setActionSuccess(null);
                    setSelectedProductId(p.id);
                  }}
                  className={`w-full text-left rounded-lg border p-3 transition-colors ${
                    activeProduct?.id === p.id
                      ? 'border-blue-500 bg-blue-500/10'
                      : 'border-slate-800 bg-[#070B14] hover:border-slate-700'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-[11px] text-slate-400">#{p.id} · v{p.version}</span>
                    <ReviewStatusBadge status={p.review_status} />
                  </div>
                  <div className="text-sm font-semibold text-white mt-1 truncate">
                    {p.canonical_name}
                  </div>
                  <div className="text-xs text-slate-400 mt-0.5 truncate">
                    {p.category} · Brand: {p.brand}
                  </div>
                  {p.review_reason && (
                    <div className="text-[11px] text-amber-300/90 mt-1 line-clamp-2">
                      {p.review_reason}
                    </div>
                  )}
                </button>
              ))}
            </div>
          )}
        </aside>

        {/* Right Inspection & Editing Panel */}
        <section className="lg:col-span-8 space-y-6">
          {!activeProduct ? (
            <EmptyState
              title="Select a product to review"
              description="Choose any record from the pending queue on the left or navigate from the Product Catalog."
            />
          ) : (
            <div className="glass-panel rounded-xl p-5 space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h2 className="text-lg font-bold text-white">{activeProduct.canonical_name}</h2>
                    <ReviewStatusBadge status={activeProduct.review_status} />
                    <ApprovalSourceBadge source={activeProduct.approval_source} />
                  </div>
                  <p className="text-xs font-mono text-slate-400 mt-0.5">
                    Product #{activeProduct.id} · Version {activeProduct.version} ·{' '}
                    <Link to={`/products/${activeProduct.id}`} className="text-blue-400 underline">
                      View Full Diagnostics
                    </Link>
                  </p>
                </div>
              </div>

              {/* Side-by-Side Images */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <div className="space-y-1.5">
                  <div className="text-xs text-slate-400">Original Crop</div>
                  <AssetImage assetId={cropAsset?.id} alt="Original crop" className="w-full h-48" />
                </div>
                <div className="space-y-1.5">
                  <div className="text-xs text-slate-400">Isolated RGBA Cutout</div>
                  <AssetImage
                    assetId={rgbaAsset?.id}
                    alt="RGBA cutout"
                    checkerboard
                    className="w-full h-48"
                  />
                </div>
              </div>

              {/* Signals & Live OCR Evidence */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 rounded-lg border border-slate-800 bg-[#070B14]/80 p-3.5">
                <div className="space-y-2">
                  <SignalMeter label="Heuristic Pipeline Score" value={activeProduct.overall_confidence} />
                  <SignalMeter label="Segmentation Agreement IoU" value={activeProduct.segmentation_quality_score} />
                </div>
                <div className="space-y-1.5 text-xs">
                  <div className="inline-flex items-center gap-1.5 font-semibold text-slate-300">
                    <ScanText className="w-3.5 h-3.5 text-blue-400" />
                    OCR Evidence ({productOcrQuery.data?.length ?? 0})
                  </div>
                  {(productOcrQuery.data ?? []).length === 0 ? (
                    <div className="text-slate-500">No OCR text tokens detected.</div>
                  ) : (
                    <div className="flex flex-wrap gap-1.5">
                      {(productOcrQuery.data ?? []).slice(0, 6).map((ocr) => (
                        <span
                          key={ocr.id}
                          className="font-mono text-[11px] px-2 py-0.5 rounded bg-slate-800 text-slate-200 border border-slate-700"
                        >
                          {ocr.raw_text} ({ocr.confidence.toFixed(2)})
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              </div>

              {/* Editable Attributes Form */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
                {[
                  ['canonical_name', 'Canonical Name'],
                  ['category', 'Category'],
                  ['brand', 'Brand Candidate'],
                  ['size_or_weight', 'Size / Weight'],
                  ['primary_color', 'Primary Color'],
                  ['secondary_color', 'Secondary Color'],
                  ['variant', 'Variant'],
                  ['barcode_value', 'Barcode Value'],
                ].map(([fieldKey, label]) => (
                  <div key={fieldKey}>
                    <label
                      htmlFor={`edit-${fieldKey}`}
                      className="block font-medium text-slate-300 mb-1"
                    >
                      {label}
                    </label>
                    <input
                      id={`edit-${fieldKey}`}
                      type="text"
                      value={formState[fieldKey as keyof typeof formState]}
                      onChange={(e) =>
                        setFormState((s) => ({ ...s, [fieldKey]: e.target.value }))
                      }
                      className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
                    />
                  </div>
                ))}

                <div className="sm:col-span-2">
                  <label htmlFor="edit-description" className="block font-medium text-slate-300 mb-1">
                    Description
                  </label>
                  <textarea
                    id="edit-description"
                    rows={2}
                    value={formState.description}
                    onChange={(e) => setFormState((s) => ({ ...s, description: e.target.value }))}
                    className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
                  />
                </div>

                <div className="sm:col-span-2">
                  <label htmlFor="edit-reason" className="block font-medium text-slate-300 mb-1">
                    Correction / Review Explanation
                  </label>
                  <input
                    id="edit-reason"
                    type="text"
                    value={formState.correction_reason}
                    onChange={(e) => {
                      setFormState((s) => ({ ...s, correction_reason: e.target.value }));
                      setDecisionReason(e.target.value);
                    }}
                    className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-sm text-white focus:outline-none focus:border-blue-500"
                  />
                </div>
              </div>

              {/* Action Controls */}
              <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-slate-800">
                <button
                  type="button"
                  disabled={saveAttributesMutation.isPending}
                  onClick={() => saveAttributesMutation.mutate(activeProduct)}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-xs font-semibold text-white transition-colors"
                >
                  <Save className="w-3.5 h-3.5" />
                  Save Attribute Corrections
                </button>

                <div className="flex items-center gap-2.5">
                  <button
                    type="button"
                    disabled={rejectMutation.isPending}
                    onClick={() => setConfirmRejectOpen(true)}
                    className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg border border-rose-500/40 bg-rose-500/15 hover:bg-rose-500/25 text-xs font-semibold text-rose-200 transition-colors"
                  >
                    <XCircle className="w-3.5 h-3.5" />
                    Reject
                  </button>
                  <button
                    type="button"
                    disabled={approveMutation.isPending}
                    onClick={() => approveMutation.mutate(activeProduct)}
                    className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white transition-colors"
                  >
                    <Check className="w-3.5 h-3.5" />
                    Approve Product
                  </button>
                </div>
              </div>

              {/* Correction Audit Log */}
              {activeProduct.correction_history.length > 0 && (
                <div className="pt-3 border-t border-slate-800 space-y-2">
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-300">
                    <History className="w-3.5 h-3.5 text-blue-400" />
                    Correction History ({activeProduct.correction_history.length})
                  </div>
                  <div className="space-y-1.5 max-h-40 overflow-y-auto">
                    {activeProduct.correction_history.map((h) => (
                      <div
                        key={h.id}
                        className="rounded-lg bg-[#070B14] border border-slate-800 px-3 py-2 text-xs flex justify-between gap-2"
                      >
                        <div>
                          <span className="font-mono text-blue-300">{h.field_name}</span>:{' '}
                          <span className="text-slate-400">{h.previous_value ?? '—'}</span> →{' '}
                          <span className="text-white">{h.new_value ?? '—'}</span>
                        </div>
                        <span className="font-mono text-[11px] text-slate-500 shrink-0">
                          {h.corrected_by}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Side-by-Side Duplicate Candidate Comparison Section */}
          {pendingDuplicates.length > 0 && (
            <section className="glass-panel rounded-xl p-5 space-y-4">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold text-white">
                  Ambiguous Duplicate Candidates ({pendingDuplicates.length})
                </h2>
              </div>
              <div className="space-y-3">
                {pendingDuplicates.map((dup) => (
                  <DuplicateComparisonCard
                    key={dup.id}
                    dup={dup}
                    busy={duplicateMutation.isPending}
                    onKeepSeparate={(d) =>
                      duplicateMutation.mutate({ dup: d, action: 'KEEP_SEPARATE' })
                    }
                    onRequestMerge={(d) => setConfirmMergeDup(d)}
                  />
                ))}
              </div>
            </section>
          )}
        </section>
      </div>

      <ConfirmDialog
        open={confirmRejectOpen && Boolean(activeProduct)}
        title={`Reject Product #${activeProduct?.id}?`}
        description="Rejecting marks this candidate REJECTED and excludes it from approved catalog exports. Source video observations and RGBA assets remain preserved in the database."
        confirmLabel="Confirm Reject"
        busy={rejectMutation.isPending}
        onCancel={() => setConfirmRejectOpen(false)}
        onConfirm={() => activeProduct && rejectMutation.mutate(activeProduct)}
      />

      <ConfirmDialog
        open={confirmMergeDup !== null}
        title={`Merge Product #${confirmMergeDup?.product_b_id} into #${confirmMergeDup?.product_a_id}?`}
        description="Merging transfers all observations, assets, and OCR records onto the primary product and archives the secondary product record. This action is audited and cannot be undone via this endpoint."
        confirmLabel="Confirm Merge"
        busy={duplicateMutation.isPending}
        onCancel={() => setConfirmMergeDup(null)}
        onConfirm={() =>
          confirmMergeDup &&
          duplicateMutation.mutate({
            dup: confirmMergeDup,
            action: 'MERGE',
            primaryId: confirmMergeDup.product_a_id ?? undefined,
          })
        }
      />
    </div>
  );
};
