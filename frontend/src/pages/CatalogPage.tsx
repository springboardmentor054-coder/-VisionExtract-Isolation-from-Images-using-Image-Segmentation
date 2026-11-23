import React, { useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  CheckSquare,
  ChevronLeft,
  ChevronRight,
  LayoutGrid,
  Layers,
  List,
  Search,
} from 'lucide-react';
import { apiClient } from '../api/client';
import { AssetImage } from '../components/AssetImage';
import { ConfirmDialog, PageHeader, SkeletonCard } from '../components/DesignSystem';
import { EmptyState } from '../components/EmptyState';
import { ErrorBanner } from '../components/ErrorBanner';
import { ApprovalSourceBadge, ReviewStatusBadge, SignalMeter } from '../components/StatusBadge';
import { useToast } from '../components/ToastContext';
import { useReviewerSession } from '../context/ReviewerSessionContext';
import type { Product, ReviewStatus } from '../types/api';

const PAGE_SIZE = 12;

export const CatalogPage: React.FC = () => {
  const queryClient = useQueryClient();
  const { pushToast } = useToast();
  const { operatorLabel } = useReviewerSession();
  const [searchParams, setSearchParams] = useSearchParams();

  const initialJobId = searchParams.get('video_job_id');
  const [searchInput, setSearchInput] = useState(searchParams.get('search') || '');
  const [statusFilter, setStatusFilter] = useState<ReviewStatus | ''>(
    (searchParams.get('review_status') as ReviewStatus) || ''
  );
  const [categoryFilter, setCategoryFilter] = useState(searchParams.get('category') || '');
  const [sortBy, setSortBy] = useState<
    'created_at' | 'overall_confidence' | 'observation_count' | 'canonical_name'
  >('created_at');
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('desc');
  const [viewMode, setViewMode] = useState<'grid' | 'list'>('grid');
  const [imageMode, setImageMode] = useState<'RGBA_CUTOUT' | 'ORIGINAL_CROP'>('RGBA_CUTOUT');
  const [selectedIds, setSelectedIds] = useState<number[]>([]);
  const [bulkApproveOpen, setBulkApproveOpen] = useState(false);
  const [offset, setOffset] = useState(0);

  const videoJobId = initialJobId ? Number(initialJobId) : undefined;

  const catalogQuery = useQuery({
    queryKey: [
      'products-paged',
      {
        search: searchInput || undefined,
        review_status: statusFilter || undefined,
        category: categoryFilter || undefined,
        video_job_id: videoJobId,
        sort_by: sortBy,
        sort_dir: sortDir,
        limit: PAGE_SIZE,
        offset,
      },
    ],
    queryFn: () =>
      apiClient.listProductsPaged({
        search: searchInput || undefined,
        review_status: statusFilter || undefined,
        category: categoryFilter || undefined,
        video_job_id: videoJobId,
        sort_by: sortBy,
        sort_dir: sortDir,
        limit: PAGE_SIZE,
        offset,
      }),
  });

  const bulkApproveMutation = useMutation({
    mutationFn: (productsToApprove: Product[]) =>
      apiClient.bulkApproveProducts({
        items: productsToApprove.map((p) => ({
          product_id: p.id,
          expected_version: p.version,
        })),
        reviewer: operatorLabel,
        reason: 'Bulk approval from Product Catalog',
      }),
    onSuccess: (res) => {
      setBulkApproveOpen(false);
      setSelectedIds([]);
      pushToast({
        title: `Bulk approved ${res.approved_count} product(s)`,
        description:
          res.conflicts.length > 0
            ? `${res.conflicts.length} skipped due to version conflict.`
            : undefined,
        tone: res.conflicts.length > 0 ? 'warning' : 'success',
      });
      queryClient.invalidateQueries({ queryKey: ['products-paged'] });
      queryClient.invalidateQueries({ queryKey: ['review-pending'] });
      queryClient.invalidateQueries({ queryKey: ['system-metrics'] });
    },
    onError: (err) => {
      setBulkApproveOpen(false);
      pushToast({
        title: 'Bulk approval failed',
        description: (err as Error).message,
        tone: 'error',
      });
    },
  });

  const pickProductAssetId = (product: Product): number | null => {
    const preferred =
      product.assets.find((a) => a.asset_type === imageMode && a.is_primary) ||
      product.assets.find((a) => a.asset_type === imageMode) ||
      product.assets.find((a) => a.asset_type === 'RGBA_CUTOUT') ||
      product.assets[0];
    return preferred?.id ?? null;
  };

  const toggleSelect = (id: number) => {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  };

  const total = catalogQuery.data?.total ?? 0;
  const items = catalogQuery.data?.items ?? [];
  const selectedProducts = items.filter((p) => selectedIds.includes(p.id));

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="VISUAL PRODUCT COLLECTION"
        title="Product Catalog"
        badge={`${total} Records`}
        subtitle={`Deduplicated product records with transparent SAM 2.1 / YOLO11 cutouts, original crops, and evidence provenance.${
          videoJobId ? ` Filtered to VideoJob #${videoJobId}.` : ''
        }`}
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <div className="flex items-center gap-1 rounded-sm border border-[#222228] bg-[#111114] p-1">
              <button
                type="button"
                aria-pressed={imageMode === 'RGBA_CUTOUT'}
                onClick={() => setImageMode('RGBA_CUTOUT')}
                className={`px-3 py-1.5 rounded-sm font-mono text-[11px] uppercase tracking-wider transition-colors ${
                  imageMode === 'RGBA_CUTOUT'
                    ? 'bg-[#D4FF00] text-[#09090B] font-semibold'
                    : 'text-[#A1A1AA] hover:text-white'
                }`}
              >
                RGBA Cutouts
              </button>
              <button
                type="button"
                aria-pressed={imageMode === 'ORIGINAL_CROP'}
                onClick={() => setImageMode('ORIGINAL_CROP')}
                className={`px-3 py-1.5 rounded-sm font-mono text-[11px] uppercase tracking-wider transition-colors ${
                  imageMode === 'ORIGINAL_CROP'
                    ? 'bg-[#D4FF00] text-[#09090B] font-semibold'
                    : 'text-[#A1A1AA] hover:text-white'
                }`}
              >
                Original Crops
              </button>
            </div>

            <div className="flex items-center gap-1 rounded-sm border border-[#222228] bg-[#111114] p-1">
              <button
                type="button"
                aria-label="Grid view"
                aria-pressed={viewMode === 'grid'}
                onClick={() => setViewMode('grid')}
                className={`p-1.5 rounded-sm transition-colors ${
                  viewMode === 'grid' ? 'bg-[#222228] text-[#D4FF00]' : 'text-[#A1A1AA] hover:text-white'
                }`}
              >
                <LayoutGrid className="w-4 h-4" />
              </button>
              <button
                type="button"
                aria-label="List view"
                aria-pressed={viewMode === 'list'}
                onClick={() => setViewMode('list')}
                className={`p-1.5 rounded-sm transition-colors ${
                  viewMode === 'list' ? 'bg-[#222228] text-[#D4FF00]' : 'text-[#A1A1AA] hover:text-white'
                }`}
              >
                <List className="w-4 h-4" />
              </button>
            </div>
          </div>
        }
      />

      {/* Search, Filters & Sort Controls */}
      <div className="glass-panel rounded-xl p-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
        <div className="relative">
          <Search className="w-4 h-4 text-slate-500 absolute left-3 top-2.5" />
          <input
            type="search"
            value={searchInput}
            onChange={(e) => {
              setOffset(0);
              setSearchInput(e.target.value);
            }}
            placeholder="Search name, brand, category..."
            aria-label="Search catalog products"
            className="w-full pl-9 pr-3 py-2 rounded-lg border border-slate-700 bg-[#070B14] text-sm text-white placeholder:text-slate-500 focus:outline-none focus:border-blue-500"
          />
        </div>

        <select
          value={statusFilter}
          onChange={(e) => {
            setOffset(0);
            setStatusFilter(e.target.value as ReviewStatus | '');
          }}
          aria-label="Filter by review status"
          className="rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-sm text-white"
        >
          <option value="">All Review Statuses</option>
          <option value="PENDING_REVIEW">Pending Review</option>
          <option value="NEEDS_REVIEW">Needs Review</option>
          <option value="APPROVED">Approved</option>
          <option value="REJECTED">Rejected</option>
        </select>

        <input
          type="text"
          value={categoryFilter}
          onChange={(e) => {
            setOffset(0);
            setCategoryFilter(e.target.value);
          }}
          placeholder="Category (e.g. cup)"
          aria-label="Filter by exact category"
          className="rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-sm text-white placeholder:text-slate-500"
        />

        <select
          value={`${sortBy}:${sortDir}`}
          onChange={(e) => {
            const [sb, sd] = e.target.value.split(':') as [typeof sortBy, typeof sortDir];
            setOffset(0);
            setSortBy(sb);
            setSortDir(sd);
          }}
          aria-label="Sort catalog products"
          className="rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-sm text-white"
        >
          <option value="created_at:desc">Newest First</option>
          <option value="overall_confidence:desc">Highest Pipeline Score</option>
          <option value="overall_confidence:asc">Lowest Pipeline Score</option>
          <option value="observation_count:desc">Most Observations</option>
          <option value="canonical_name:asc">Name (A–Z)</option>
        </select>

        <div className="flex items-center justify-between gap-2">
          {videoJobId && (
            <button
              type="button"
              onClick={() => {
                searchParams.delete('video_job_id');
                setSearchParams(searchParams);
              }}
              className="px-3 py-2 rounded-lg border border-slate-700 text-xs text-slate-300 hover:bg-slate-800"
            >
              Clear Job #{videoJobId}
            </button>
          )}
          <span className="text-xs font-mono text-slate-400 ml-auto tabular-nums">
            {total} record{total === 1 ? '' : 's'}
          </span>
        </div>
      </div>

      {/* Safe Bulk Selection Bar */}
      {selectedIds.length > 0 && (
        <div className="rounded-xl border border-blue-500/40 bg-blue-500/10 px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs">
          <span className="font-medium text-blue-100">
            {selectedIds.length} product record{selectedIds.length === 1 ? '' : 's'} selected
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setSelectedIds([])}
              className="px-3 py-1.5 rounded-lg border border-slate-700 text-slate-300 hover:bg-slate-800"
            >
              Clear Selection
            </button>
            <button
              type="button"
              onClick={() => setBulkApproveOpen(true)}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 font-semibold text-white"
            >
              <CheckSquare className="w-3.5 h-3.5" />
              Bulk Approve Selected
            </button>
          </div>
        </div>
      )}

      {catalogQuery.isError && (
        <ErrorBanner
          title="Unable to load catalog products"
          message={(catalogQuery.error as Error).message}
          onRetry={() => catalogQuery.refetch()}
        />
      )}

      {catalogQuery.isLoading ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
          {Array.from({ length: 8 }).map((_, idx) => (
            <SkeletonCard key={idx} heightClass="h-72" />
          ))}
        </div>
      ) : items.length === 0 ? (
        <EmptyState
          title="No products match your filters"
          description="Try clearing search/status filters or process a product video first."
        />
      ) : viewMode === 'grid' ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
          {items.map((product) => {
            const isSelected = selectedIds.includes(product.id);
            return (
              <div
                key={product.id}
                className={`glass-card-interactive rounded-xl overflow-hidden flex flex-col relative ${
                  isSelected ? 'ring-2 ring-blue-500' : ''
                }`}
              >
                <div className="absolute top-4 left-4 z-10">
                  <input
                    type="checkbox"
                    checked={isSelected}
                    aria-label={`Select product ${product.canonical_name}`}
                    onChange={() => toggleSelect(product.id)}
                    className="w-4 h-4 rounded border-slate-600 bg-slate-900/90 text-blue-500 cursor-pointer"
                  />
                </div>
                <Link to={`/products/${product.id}`} className="flex-1 flex flex-col">
                  <div className="p-3">
                    <AssetImage
                      assetId={pickProductAssetId(product)}
                      alt={product.canonical_name}
                      checkerboard={imageMode === 'RGBA_CUTOUT'}
                      className="w-full h-44"
                    />
                  </div>

                  <div className="px-4 pb-4 flex-1 flex flex-col justify-between space-y-3">
                    <div className="space-y-1.5">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono text-[11px] text-slate-500">
                          #{product.id} · Tracks {product.source_track_ids_json.join(', ') || '—'}
                        </span>
                        <ReviewStatusBadge status={product.review_status} />
                      </div>
                      <h2 className="text-sm font-semibold text-white hover:text-blue-300 transition-colors line-clamp-1">
                        {product.canonical_name}
                      </h2>
                      <div className="text-xs text-slate-400 flex flex-wrap gap-x-2 gap-y-0.5">
                        <span>
                          Category: <strong className="text-slate-200">{product.category}</strong>
                        </span>
                        <span>·</span>
                        <span>
                          Brand:{' '}
                          <strong className={product.is_verified_identity ? 'text-emerald-300' : 'text-slate-300'}>
                            {product.brand}
                          </strong>
                        </span>
                      </div>
                    </div>

                    <div className="space-y-2 pt-2 border-t border-slate-800/80">
                      <SignalMeter
                        label="Heuristic Pipeline Score"
                        value={product.overall_confidence}
                        hint="Combined frame/detection/identity heuristic score (not statistical accuracy)"
                      />
                      <div className="flex items-center justify-between text-[11px]">
                        <ApprovalSourceBadge source={product.approval_source} />
                        <span className="inline-flex items-center gap-1 text-slate-400 font-mono">
                          <Layers className="w-3 h-3" />
                          {product.observation_count} obs
                        </span>
                      </div>
                    </div>
                  </div>
                </Link>
              </div>
            );
          })}
        </div>
      ) : (
        <div className="glass-panel rounded-xl overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-[#060A13]/70 text-slate-400 uppercase text-[11px]">
                <tr>
                  <th className="px-4 py-3 w-10" />
                  <th className="px-4 py-3">Asset</th>
                  <th className="px-4 py-3">Product</th>
                  <th className="px-4 py-3">Category / Brand</th>
                  <th className="px-4 py-3">Status</th>
                  <th className="px-4 py-3">Heuristic Score</th>
                  <th className="px-4 py-3 text-right">Inspect</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80">
                {items.map((product) => (
                  <tr key={product.id} className="hover:bg-slate-800/30">
                    <td className="px-4 py-3">
                      <input
                        type="checkbox"
                        checked={selectedIds.includes(product.id)}
                        aria-label={`Select product ${product.canonical_name}`}
                        onChange={() => toggleSelect(product.id)}
                        className="w-4 h-4 rounded border-slate-600 bg-slate-900 text-blue-500"
                      />
                    </td>
                    <td className="px-4 py-3">
                      <AssetImage
                        assetId={pickProductAssetId(product)}
                        alt={product.canonical_name}
                        checkerboard={imageMode === 'RGBA_CUTOUT'}
                        className="w-14 h-14"
                      />
                    </td>
                    <td className="px-4 py-3">
                      <Link
                        to={`/products/${product.id}`}
                        className="font-semibold text-white hover:text-blue-300"
                      >
                        {product.canonical_name}
                      </Link>
                      <div className="font-mono text-[11px] text-slate-500">
                        #{product.id} · v{product.version} · {product.observation_count} obs
                      </div>
                    </td>
                    <td className="px-4 py-3 text-slate-300">
                      <div>{product.category}</div>
                      <div className="text-[11px] text-slate-400">Brand: {product.brand}</div>
                    </td>
                    <td className="px-4 py-3 space-y-1">
                      <ReviewStatusBadge status={product.review_status} />
                      <div>
                        <ApprovalSourceBadge source={product.approval_source} />
                      </div>
                    </td>
                    <td className="px-4 py-3 font-mono text-slate-200 tabular-nums">
                      {product.overall_confidence.toFixed(2)}
                    </td>
                    <td className="px-4 py-3 text-right">
                      <Link
                        to={`/products/${product.id}`}
                        className="px-3 py-1.5 rounded border border-slate-700 hover:bg-slate-800 text-blue-300 font-medium"
                      >
                        Details
                      </Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Pagination */}
      {total > PAGE_SIZE && (
        <div className="flex items-center justify-between pt-2">
          <div className="text-xs text-slate-400 font-mono tabular-nums">
            Showing {offset + 1}–{Math.min(offset + PAGE_SIZE, total)} of {total}
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={offset === 0}
              onClick={() => setOffset((o) => Math.max(0, o - PAGE_SIZE))}
              className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg border border-slate-700 bg-[#0D1322] text-xs text-slate-200 disabled:opacity-40"
            >
              <ChevronLeft className="w-3.5 h-3.5" /> Prev
            </button>
            <button
              type="button"
              disabled={offset + PAGE_SIZE >= total}
              onClick={() => setOffset((o) => o + PAGE_SIZE)}
              className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg border border-slate-700 bg-[#0D1322] text-xs text-slate-200 disabled:opacity-40"
            >
              Next <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      )}

      <ConfirmDialog
        open={bulkApproveOpen}
        title={`Bulk Approve ${selectedProducts.length} Selected Product(s)?`}
        description="Each record is approved with optimistic version verification (expected_version). Any record modified concurrently by another reviewer will be safely skipped without overwriting."
        confirmLabel="Approve Selected"
        tone="primary"
        busy={bulkApproveMutation.isPending}
        onCancel={() => setBulkApproveOpen(false)}
        onConfirm={() => bulkApproveMutation.mutate(selectedProducts)}
      />
    </div>
  );
};
