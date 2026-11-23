import React, { useState } from 'react';
import { Download, FileJson, FileSpreadsheet, FolderArchive } from 'lucide-react';
import { downloadExportFile } from '../api/client';
import { isDemoMode } from '../api/demoProvider';
import { PageHeader } from '../components/DesignSystem';
import { ErrorBanner } from '../components/ErrorBanner';
import type { ReviewStatus } from '../types/api';

export const ExportsPage: React.FC = () => {
  const demo = isDemoMode();
  const [reviewStatus, setReviewStatus] = useState<ReviewStatus | ''>('');
  const [videoJobId, setVideoJobId] = useState('');
  const [downloadingKey, setDownloadingKey] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);

  const buildQueryString = () => {
    const qs = new URLSearchParams();
    if (reviewStatus) qs.set('review_status', reviewStatus);
    if (videoJobId.trim()) qs.set('video_job_id', videoJobId.trim());
    const str = qs.toString();
    return str ? `?${str}` : '';
  };

  const triggerDownload = async (key: string, path: string, fallbackName: string) => {
    setErrorMsg(null);
    setSuccessMsg(null);
    setDownloadingKey(key);
    try {
      await downloadExportFile(`${path}${buildQueryString()}`, fallbackName);
      setSuccessMsg(
        demo
          ? `Exported ${fallbackName} directly from your browser-local demo catalog (including any session corrections).`
          : `Downloaded ${fallbackName} from live catalog database.`
      );
    } catch (err) {
      setErrorMsg((err as Error).message || 'Export download failed.');
    } finally {
      setDownloadingKey(null);
    }
  };

  const cards = [
    {
      key: 'json',
      title: 'Structured Catalog (JSON)',
      desc: 'Full product schema with AI initial baseline, verification provenance, track IDs, and asset metadata.',
      path: '/api/v1/exports/catalog.json',
      filename: demo ? 'visionextract_demo_catalog.json' : 'visionextract_catalog.json',
      icon: FileJson,
      accent: 'text-[#D4FF00]',
      disabledInDemo: false,
    },
    {
      key: 'csv',
      title: 'Catalog Spreadsheet (CSV)',
      desc: 'Flat tabular catalog export compatible with ERP, PIM, Excel, and e-commerce bulk import templates.',
      path: '/api/v1/exports/catalog.csv',
      filename: demo ? 'visionextract_demo_catalog.csv' : 'visionextract_catalog.csv',
      icon: FileSpreadsheet,
      accent: 'text-emerald-400',
      disabledInDemo: false,
    },
    {
      key: 'zip',
      title: 'Product Visual Assets (ZIP)',
      desc: demo
        ? 'Server-side ZIP bundling of RGBA PNG cutouts requires the local FastAPI backend. Use JSON or CSV export in static Demo Mode.'
        : 'Compressed archive bundling transparent RGBA PNG cutouts, original crops, and catalog_manifest.json.',
      path: '/api/v1/exports/assets.zip',
      filename: 'visionextract_assets.zip',
      icon: FolderArchive,
      accent: 'text-sky-400',
      disabledInDemo: true,
    },
  ];

  return (
    <div className="space-y-6 max-w-4xl">
      <PageHeader
        eyebrow="CATALOG DELIVERY"
        title="Catalog Exports"
        badge={demo ? 'Browser-Local JSON / CSV' : 'SQLite Store Exports'}
        subtitle={
          demo
            ? 'Download structured JSON or CSV exports of the recorded five-video demo catalog, including any browser-local corrections made in this session.'
            : 'Download production-ready JSON, CSV, or ZIP asset packages directly from the SQLite catalog store.'
        }
      />

      {/* Scope Filters */}
      <div className="obsidian-panel rounded-lg p-4 grid grid-cols-1 sm:grid-cols-2 gap-4">
        <div>
          <label htmlFor="export-status" className="block font-mono text-[11px] uppercase tracking-wider text-[#A1A1AA] mb-1.5">
            Filter by Review Status
          </label>
          <select
            id="export-status"
            value={reviewStatus}
            onChange={(e) => setReviewStatus(e.target.value as ReviewStatus | '')}
            className="w-full rounded-sm border border-[#2A2A32] bg-[#09090B] px-3 py-2 text-sm text-white"
          >
            <option value="">All Non-Archived Products</option>
            <option value="APPROVED">Approved Only (Catalog Ready)</option>
            <option value="NEEDS_REVIEW">Needs Review</option>
            <option value="PENDING_REVIEW">Pending Review</option>
            <option value="REJECTED">Rejected Only</option>
          </select>
        </div>

        <div>
          <label htmlFor="export-job-id" className="block font-mono text-[11px] uppercase tracking-wider text-[#A1A1AA] mb-1.5">
            Optional VideoJob ID Scope
          </label>
          <input
            id="export-job-id"
            type="number"
            value={videoJobId}
            onChange={(e) => setVideoJobId(e.target.value)}
            placeholder="Leave empty for full catalog (e.g. 1–5)"
            className="w-full rounded-sm border border-[#2A2A32] bg-[#09090B] px-3 py-2 text-sm text-white placeholder:text-[#52525B]"
          />
        </div>
      </div>

      {errorMsg && <ErrorBanner title="Export Error" message={errorMsg} />}
      {successMsg && (
        <div
          role="status"
          className="rounded-lg border border-emerald-500/35 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-200"
        >
          {successMsg}
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {cards.map((c) => {
          const Icon = c.icon;
          const busy = downloadingKey === c.key;
          const isDisabled = busy || (demo && c.disabledInDemo);
          return (
            <div
              key={c.key}
              className="obsidian-panel rounded-lg p-5 flex flex-col justify-between space-y-5"
            >
              <div className="space-y-2.5">
                <div className="w-10 h-10 rounded-sm bg-[#09090B] border border-[#222228] flex items-center justify-center">
                  <Icon className={`w-5 h-5 ${c.accent}`} />
                </div>
                <h2 className="font-display text-base font-semibold text-white">{c.title}</h2>
                <p className="text-xs text-[#A1A1AA] leading-relaxed">{c.desc}</p>
              </div>
              <button
                type="button"
                disabled={isDisabled}
                onClick={() => triggerDownload(c.key, c.path, c.filename)}
                className={`w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-sm font-mono text-xs uppercase tracking-wider transition-colors ${
                  isDisabled
                    ? 'bg-[#18181D] border border-[#2A2A32] text-[#52525B] cursor-not-allowed'
                    : 'signal-btn'
                }`}
              >
                <Download className="w-3.5 h-3.5" />
                {busy
                  ? 'Exporting...'
                  : demo && c.disabledInDemo
                  ? 'Local Backend Only'
                  : `Download ${c.key.toUpperCase()}`}
              </button>
            </div>
          );
        })}
      </div>
    </div>
  );
};
