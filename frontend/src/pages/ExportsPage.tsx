import React, { useState } from 'react';
import { Download, FileJson, FileSpreadsheet, FolderArchive } from 'lucide-react';
import { downloadExportFile } from '../api/client';
import { ErrorBanner } from '../components/ErrorBanner';
import type { ReviewStatus } from '../types/api';

export const ExportsPage: React.FC = () => {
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
      setSuccessMsg(`Downloaded ${fallbackName} from live catalog database.`);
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
      desc: 'Full product schema with AI initial baseline, human verification provenance, track IDs, and asset metadata.',
      path: '/api/v1/exports/catalog.json',
      filename: 'visionextract_catalog.json',
      icon: FileJson,
      accent: 'text-blue-400',
    },
    {
      key: 'csv',
      title: 'Catalog Spreadsheet (CSV)',
      desc: 'Flat tabular catalog export compatible with ERP, PIM, Excel, and e-commerce bulk import templates.',
      path: '/api/v1/exports/catalog.csv',
      filename: 'visionextract_catalog.csv',
      icon: FileSpreadsheet,
      accent: 'text-emerald-400',
    },
    {
      key: 'zip',
      title: 'Product Visual Assets (ZIP)',
      desc: 'Compressed archive bundling transparent RGBA PNG cutouts, original crops, and catalog_manifest.json.',
      path: '/api/v1/exports/assets.zip',
      filename: 'visionextract_assets.zip',
      icon: FolderArchive,
      accent: 'text-violet-400',
    },
  ];

  return (
    <div className="space-y-6 max-w-4xl">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-white">Catalog Exports</h1>
        <p className="text-sm text-slate-400 mt-0.5">
          Download production-ready JSON, CSV, or ZIP asset packages directly from the SQLite catalog store.
        </p>
      </div>

      {/* Scope Filters */}
      <div className="rounded-xl border border-slate-800 bg-[#0D1322] p-4 grid grid-cols-1 sm:grid-cols-2 gap-4">
        <div>
          <label htmlFor="export-status" className="block text-xs font-medium text-slate-300 mb-1">
            Filter by Review Status
          </label>
          <select
            id="export-status"
            value={reviewStatus}
            onChange={(e) => setReviewStatus(e.target.value as ReviewStatus | '')}
            className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-sm text-white"
          >
            <option value="">All Non-Archived Products</option>
            <option value="APPROVED">Approved Only (Catalog Ready)</option>
            <option value="NEEDS_REVIEW">Needs Review</option>
            <option value="PENDING_REVIEW">Pending Review</option>
            <option value="REJECTED">Rejected Only</option>
          </select>
        </div>

        <div>
          <label htmlFor="export-job-id" className="block text-xs font-medium text-slate-300 mb-1">
            Optional VideoJob ID Scope
          </label>
          <input
            id="export-job-id"
            type="number"
            value={videoJobId}
            onChange={(e) => setVideoJobId(e.target.value)}
            placeholder="Leave empty for full catalog"
            className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-sm text-white placeholder:text-slate-500"
          />
        </div>
      </div>

      {errorMsg && <ErrorBanner title="Export Error" message={errorMsg} />}
      {successMsg && (
        <div
          role="status"
          className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-200"
        >
          {successMsg}
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {cards.map((c) => {
          const Icon = c.icon;
          const busy = downloadingKey === c.key;
          return (
            <div
              key={c.key}
              className="rounded-xl border border-slate-800 bg-[#0D1322] p-5 flex flex-col justify-between space-y-5"
            >
              <div className="space-y-2.5">
                <div className="w-10 h-10 rounded-lg bg-[#070B14] border border-slate-800 flex items-center justify-center">
                  <Icon className={`w-5 h-5 ${c.accent}`} />
                </div>
                <h2 className="text-base font-semibold text-white">{c.title}</h2>
                <p className="text-xs text-slate-400 leading-relaxed">{c.desc}</p>
              </div>
              <button
                type="button"
                disabled={busy}
                onClick={() => triggerDownload(c.key, c.path, c.filename)}
                className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-xs font-semibold text-white transition-colors"
              >
                <Download className="w-3.5 h-3.5" />
                {busy ? 'Downloading...' : `Download ${c.key.toUpperCase()}`}
              </button>
            </div>
          );
        })}
      </div>
    </div>
  );
};
