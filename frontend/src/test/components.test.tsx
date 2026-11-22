import React from 'react';
import { describe, expect, it, vi, beforeEach } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { ReviewerSessionProvider } from '../context/ReviewerSessionContext';
import { DashboardPage } from '../pages/DashboardPage';
import { UploadPage } from '../pages/UploadPage';
import { CatalogPage } from '../pages/CatalogPage';
import { ReviewWorkbenchPage } from '../pages/ReviewWorkbenchPage';
import { AgentActivityPage } from '../pages/AgentActivityPage';
import { PipelineDiagram } from '../components/PipelineDiagram';
import { ImageCompareSlider } from '../components/ImageCompareSlider';
import { ExtractionEvidenceGallery } from '../components/ExtractionEvidenceGallery';
import {
  VideoOverlayCanvas,
  computeContainedVideoBox,
  findSynchronizedSampledFrame,
  mapBboxToRendered,
} from '../components/VideoOverlayCanvas';
import { ToastProvider } from '../components/ToastContext';
import { ApiError, apiClient, getSafeAssetFileUrl } from '../api/client';
import type { Product, ProductObservation } from '../types/api';

function wrapWithProviders(ui: React.ReactElement, initialRoute = '/') {
  const qc = new QueryClient({
    defaultOptions: {
      queries: { retry: false, staleTime: 0 },
      mutations: { retry: false },
    },
  });
  return render(
    <QueryClientProvider client={qc}>
      <ToastProvider>
        <ReviewerSessionProvider>
          <MemoryRouter initialEntries={[initialRoute]}>
            <Routes>
              <Route path="*" element={ui} />
            </Routes>
          </MemoryRouter>
        </ReviewerSessionProvider>
      </ToastProvider>
    </QueryClientProvider>
  );
}

const SAMPLE_PRODUCT: Product = {
  id: 101,
  sku_code: null,
  canonical_name: 'Ceramic Cup',
  category: 'cup',
  subcategory: 'unknown',
  brand: 'unknown',
  description: 'Detected cup',
  primary_color: 'white',
  secondary_color: 'unknown',
  size_or_weight: 'unknown',
  variant: 'unknown',
  barcode_value: 'unknown',
  is_verified_identity: false,
  detected_text_summary: '',
  attributes_json: {},
  source_track_ids_json: [1],
  representative_observation_id: 1,
  representative_image_path: null,
  identity_evidence_json: {},
  quality_summary_json: {},
  review_status: 'NEEDS_REVIEW',
  review_reason: 'Brand unknown',
  overall_confidence: 0.72,
  identity_confidence: 0.75,
  ocr_confidence: 0.0,
  segmentation_quality_score: 0.65,
  primary_video_job_id: 1,
  observation_count: 3,
  is_archived: false,
  approved_by: null,
  approved_at: null,
  approval_source: 'NONE',
  ai_initial_attributes_json: { canonical_name: 'Ceramic Cup', brand: 'unknown' },
  version: 2,
  created_at: new Date().toISOString(),
  updated_at: new Date().toISOString(),
  assets: [],
  correction_history: [],
};

describe('VisionExtract Frontend Critical Components & Contracts', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('builds safe asset file URLs and rejects invalid asset IDs', () => {
    expect(getSafeAssetFileUrl(null)).toBeNull();
    expect(getSafeAssetFileUrl(-5)).toBeNull();
    expect(getSafeAssetFileUrl(42)).toBe('/api/v1/assets/42/file');
  });

  it('renders DashboardPage empty states and error retry cleanly', async () => {
    vi.spyOn(apiClient, 'getSystemMetrics').mockRejectedValueOnce(
      new ApiError(503, 'Backend temporarily unavailable')
    );
    vi.spyOn(apiClient, 'listJobs').mockResolvedValueOnce([]);
    vi.spyOn(apiClient, 'getAgentEscalations').mockResolvedValueOnce([]);

    wrapWithProviders(<DashboardPage />);

    expect(await screen.findByText(/Unable to load platform metrics/i)).toBeInTheDocument();
    expect(screen.getByText(/No videos uploaded yet/i)).toBeInTheDocument();
  });

  it('validates unsupported file extension on UploadPage before submitting', async () => {
    wrapWithProviders(<UploadPage />);

    const fileInput = screen.getByTestId('video-file-input') as HTMLInputElement;
    const badFile = new File(['not-a-video'], 'malicious.exe', { type: 'application/octet-stream' });
    fireEvent.change(fileInput, { target: { files: [badFile] } });

    expect(await screen.findByText(/Unsupported format for "malicious.exe"/i)).toBeInTheDocument();
  });

  it('renders CatalogPage products and switches between RGBA Cutouts and Original Crops', async () => {
    vi.spyOn(apiClient, 'listProductsPaged').mockResolvedValue({
      total: 1,
      limit: 12,
      offset: 0,
      items: [SAMPLE_PRODUCT],
    });

    wrapWithProviders(<CatalogPage />);

    expect(await screen.findByText('Ceramic Cup')).toBeInTheDocument();
    expect(screen.getByText(/Heuristic Pipeline Score/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Original Crops' }));
    expect(screen.getByRole('button', { name: 'Original Crops' })).toHaveClass('bg-blue-600');
  });

  it('surfaces HTTP 409 concurrency conflicts in ReviewWorkbenchPage without silent overwrite', async () => {
    vi.spyOn(apiClient, 'getSystemHealth').mockResolvedValue({
      status: 'ok',
      service: 'VisionExtract',
      version: '2.0.0-phase4',
      cuda_available: false,
      gpu_name: null,
      resnet_unet_checkpoint_exists: true,
      resnet_unet_recorded_val_iou: 0.6299,
      yolo_checkpoint_exists: true,
      retail_detector_checkpoint_exists: true,
      detector_mode: 'coco_seg',
      worker_id: 'w1',
      worker_running: true,
      review_auth_enforced: false,
      pretrained_detector_limitations: 'COCO only',
    });
    vi.spyOn(apiClient, 'getPendingReviewQueue').mockResolvedValue({
      pending_products_count: 1,
      pending_duplicates_count: 0,
      products: [SAMPLE_PRODUCT],
      duplicate_candidates: [],
    });
    vi.spyOn(apiClient, 'getProduct').mockResolvedValue(SAMPLE_PRODUCT);
    vi.spyOn(apiClient, 'correctProductAttributes').mockRejectedValueOnce(
      new ApiError(409, 'Version conflict: expected 2, current is 3.')
    );

    wrapWithProviders(<ReviewWorkbenchPage />);

    expect(await screen.findByText(/Unauthenticated Local Audit Mode/i)).toBeInTheDocument();
    const brandInput = await screen.findByLabelText(/Brand Candidate/i);
    fireEvent.change(brandInput, { target: { value: 'ARTISAN' } });

    fireEvent.click(screen.getByRole('button', { name: /Save Attribute Corrections/i }));

    expect(await screen.findByText(/Concurrency conflict \(HTTP 409\)/i)).toBeInTheDocument();
    expect(screen.getByText(/no changes are silently overwritten/i)).toBeInTheDocument();
  });

  it('expands persisted agent execution snapshot in AgentActivityPage', async () => {
    vi.spyOn(apiClient, 'listAgentLogs').mockResolvedValue([
      {
        id: 7,
        video_job_id: 1,
        product_id: 101,
        step_index: 1,
        state_before: 'INSPECTING',
        state_after: 'ESCALATED_TO_HUMAN_REVIEW',
        selected_action: 'escalate_for_review',
        tool_name: 'ReviewEscalationPolicy',
        tool_input_json: { product_id: 101 },
        tool_output_json: { reason: 'Brand unknown' },
        decision_reason: 'Product identity unverified (brand and barcode unknown)',
        evidence_snapshot_json: { rep_sharpness: 0.85 },
        retry_number: 0,
        succeeded: true,
        error_message: null,
        duration_ms: 14.3,
        created_at: new Date().toISOString(),
      },
    ]);

    wrapWithProviders(<AgentActivityPage />);

    const btn = await screen.findByRole('button', { name: /Inspect Evidence & Tool Output/i });
    fireEvent.click(btn);

    await waitFor(() => {
      expect(screen.getByText(/Tool Output JSON:/i)).toBeInTheDocument();
    });
  });

  it('supports PipelineDiagram selection and ImageCompareSlider missing asset fallback', () => {
    wrapWithProviders(
      <>
        <PipelineDiagram />
        <ImageCompareSlider beforeAssetId={null} afterAssetId={null} />
      </>
    );

    const ocrBtn = screen.getByRole('button', { name: /OCR & Color/i });
    fireEvent.click(ocrBtn);
    expect(screen.getByText(/ProductUnderstandingEngine/i)).toBeInTheDocument();
    expect(screen.getByText(/Both original crop and extracted RGBA assets are required/i)).toBeInTheDocument();
  });

  it('supports CatalogPage list view toggle and ReviewWorkbenchPage keyboard Alt+R confirmation + Escape', async () => {
    vi.spyOn(apiClient, 'listProductsPaged').mockResolvedValue({
      total: 1,
      limit: 12,
      offset: 0,
      items: [SAMPLE_PRODUCT],
    });
    wrapWithProviders(<CatalogPage />);
    expect(await screen.findByText('Ceramic Cup')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'List view' }));
    expect(screen.getByText('Heuristic Score')).toBeInTheDocument();
  });

  it('handles keyboard Alt+R confirm dialog and Escape dismissal in ReviewWorkbenchPage', async () => {
    vi.spyOn(apiClient, 'getSystemHealth').mockResolvedValue({
      status: 'ok',
      service: 'VisionExtract',
      version: '2.0.0',
      cuda_available: false,
      gpu_name: null,
      resnet_unet_checkpoint_exists: true,
      resnet_unet_recorded_val_iou: 0.6299,
      yolo_checkpoint_exists: true,
      retail_detector_checkpoint_exists: true,
      detector_mode: 'coco_seg',
      worker_id: 'w1',
      worker_running: true,
      review_auth_enforced: false,
      pretrained_detector_limitations: 'COCO only',
    });
    vi.spyOn(apiClient, 'getPendingReviewQueue').mockResolvedValue({
      pending_products_count: 1,
      pending_duplicates_count: 0,
      products: [SAMPLE_PRODUCT],
      duplicate_candidates: [],
    });
    vi.spyOn(apiClient, 'getProduct').mockResolvedValue(SAMPLE_PRODUCT);
    vi.spyOn(apiClient, 'getProductOcr').mockResolvedValue([]);

    wrapWithProviders(<ReviewWorkbenchPage />);
    expect(await screen.findByLabelText(/Brand Candidate/i)).toBeInTheDocument();

    fireEvent.keyDown(window, { key: 'r', altKey: true });
    expect(await screen.findByRole('dialog')).toBeInTheDocument();

    fireEvent.keyDown(window, { key: 'Escape' });
    await waitFor(() => {
      expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    });
  });

  it('computes letterbox-aware video coordinate scaling and sampled-frame synchronization accurately', () => {
    // Wide 1280x576 video inside 640x480 container -> scale 0.5, rendered 640x288, vertical letterbox offsetY=96
    const vLetterbox = computeContainedVideoBox(1280, 576, 640, 480);
    expect(vLetterbox.scaleX).toBeCloseTo(0.5, 4);
    expect(vLetterbox.offsetX).toBeCloseTo(0, 4);
    expect(vLetterbox.offsetY).toBeCloseTo(96, 4);
    const mapped = mapBboxToRendered({ bbox_x1: 100, bbox_y1: 200, bbox_x2: 300, bbox_y2: 400 }, vLetterbox);
    expect(mapped).toEqual({ x: 50, y: 196, width: 100, height: 100 });

    // Tall 480x640 video inside 800x400 container -> scale 0.625, rendered 300x400, horizontal offsetX=250
    const hLetterbox = computeContainedVideoBox(480, 640, 800, 400);
    expect(hLetterbox.scaleX).toBeCloseTo(0.625, 4);
    expect(hLetterbox.offsetX).toBeCloseTo(250, 4);
    expect(hLetterbox.offsetY).toBeCloseTo(0, 4);

    // Sampled-frame sync never invents overlays between unsampled frames
    const timeline = [
      { frame_index: 0, timestamp_sec: 0.0, detections: 4, catalog_detections: 2, context_detections: 2 },
      { frame_index: 30, timestamp_sec: 1.0, detections: 3, catalog_detections: 2, context_detections: 1 },
      { frame_index: 60, timestamp_sec: 2.0, detections: 2, catalog_detections: 2, context_detections: 0 },
    ];
    const hit = findSynchronizedSampledFrame(timeline, 1.05);
    expect(hit.isOnSampledFrame).toBe(true);
    expect(hit.activeFrameIndex).toBe(30);

    const miss = findSynchronizedSampledFrame(timeline, 1.5);
    expect(miss.isOnSampledFrame).toBe(false);
    expect(miss.activeFrameIndex).toBeNull();
    expect(miss.nearestFrameIndex).toBe(30);
  });

  it('handles clickable VideoOverlayCanvas boxes and ExtractionEvidenceGallery missing-asset fallback', () => {
    const onSelect = vi.fn();
    const obs: ProductObservation = {
      id: 501,
      video_job_id: 69,
      product_id: 101,
      track_id: 2,
      frame_index: 15,
      timestamp_sec: 0.5,
      bbox_x1: 480,
      bbox_y1: 20,
      bbox_x2: 650,
      bbox_y2: 450,
      coco_class_id: 39,
      coco_class_name: 'bottle',
      is_coco_product_candidate: true,
      detection_confidence: 0.91,
      sharpness_score: 0.65,
      exposure_score: 0.8,
      truncation_score: 0.9,
      visible_area_ratio: 0.1,
      visibility_score: 0.95,
      occlusion_score: 0.05,
      quality_score: 0.82,
      segmentation_iou_agreement: 0.04,
      mask_coverage_ratio: 0.01,
      mask_is_valid: false,
      segmentation_model_used: 'fallback_yolo_raw',
      source_frame_path: null,
      original_crop_path: null,
      segmentation_mask_path: null,
      rgba_asset_path: null,
      processing_status: 'FLAGGED_FOR_REVIEW',
      review_reason: 'Segmentation gate failed',
      ocr_raw_text: null,
      ocr_confidence: 0,
      is_representative_frame: true,
      needs_review: true,
      created_at: new Date().toISOString(),
    };

    wrapWithProviders(
      <>
        <VideoOverlayCanvas
          observations={[obs]}
          naturalWidth={1280}
          naturalHeight={576}
          containerWidth={640}
          containerHeight={480}
          selectedObservationId={null}
          showContextObjects
          onSelectObservation={onSelect}
        />
        <ExtractionEvidenceGallery product={null} observation={obs} assets={[]} />
      </>
    );

    fireEvent.click(screen.getByTestId('overlay-obs-501'));
    expect(onSelect).toHaveBeenCalledWith(obs);
    expect(screen.getByTestId('quality-gate-badge')).toHaveTextContent('EXTRACTION_FAILED');
    expect(screen.getByText(/Source frame unavailable/i)).toBeInTheDocument();
  });

  it('displays duplicate evidence comparison details and honors job-specific catalog filter', async () => {
    const spyCatalog = vi.spyOn(apiClient, 'listProductsPaged').mockResolvedValue({
      total: 1,
      limit: 12,
      offset: 0,
      items: [SAMPLE_PRODUCT],
    });

    wrapWithProviders(<CatalogPage />, '/catalog?video_job_id=69');
    expect(await screen.findByText('Ceramic Cup')).toBeInTheDocument();
    expect(spyCatalog).toHaveBeenCalledWith(
      expect.objectContaining({ video_job_id: 69 })
    );

    vi.spyOn(apiClient, 'getSystemHealth').mockResolvedValue({
      status: 'ok',
      service: 'VisionExtract',
      version: '2.1.0',
      cuda_available: false,
      gpu_name: null,
      resnet_unet_checkpoint_exists: true,
      resnet_unet_recorded_val_iou: 0.6299,
      yolo_checkpoint_exists: true,
      retail_detector_checkpoint_exists: true,
      detector_mode: 'coco_seg',
      worker_id: 'w1',
      worker_running: true,
      review_auth_enforced: false,
      pretrained_detector_limitations: 'COCO only',
    });
    vi.spyOn(apiClient, 'getPendingReviewQueue').mockResolvedValue({
      pending_products_count: 1,
      pending_duplicates_count: 1,
      products: [SAMPLE_PRODUCT],
      duplicate_candidates: [
        {
          id: 23,
          product_a_id: 101,
          product_b_id: 102,
          video_job_id: 69,
          track_a_id: 6,
          track_b_id: 43,
          embedding_similarity: 0.9879,
          color_similarity: 0.8222,
          ocr_similarity: 0.5,
          spatial_temporal_score: 0.8271,
          composite_similarity: 0.9055,
          decision: 'AMBIGUOUS_NEEDS_REVIEW',
          review_status: 'NEEDS_REVIEW',
          reason: "Cross-category proxy match ('bottle' vs 'vase') requires human verification",
          evidence_json: {
            category_a: 'bottle',
            category_b: 'vase',
            category_compatibility: 'COMPATIBLE_PROXY',
            simultaneous_frame_overlap: true,
            both_have_ocr: false,
          },
          resolution_action: null,
          resolved_by: null,
          resolved_at: null,
          merged_into_product_id: null,
          created_at: new Date().toISOString(),
        },
      ],
    });
    vi.spyOn(apiClient, 'getProduct').mockResolvedValue(SAMPLE_PRODUCT);
    vi.spyOn(apiClient, 'getProductOcr').mockResolvedValue([]);

    wrapWithProviders(<ReviewWorkbenchPage />);
    expect(await screen.findByText(/COMPATIBLE_PROXY/i)).toBeInTheDocument();
    expect(screen.getByText(/Simultaneous frames/i)).toBeInTheDocument();
  });

  it('initializes UploadPage and API upload defaults aligned with backend inference settings (4.0 fps, 24 frames, 0.20 conf)', async () => {
    vi.spyOn(apiClient, 'listJobs').mockResolvedValue([]);
    vi.spyOn(apiClient, 'getSystemHealth').mockResolvedValue({
      status: 'ok',
      service: 'VisionExtract',
      version: '3.0.0',
      cuda_available: true,
      gpu_name: 'NVIDIA GeForce RTX 4050 Laptop GPU',
      resnet_unet_checkpoint_exists: true,
      resnet_unet_recorded_val_iou: 0.6299,
      yolo_checkpoint_exists: true,
      retail_detector_checkpoint_exists: true,
      detector_mode: 'coco_seg',
      worker_id: 'w1',
      worker_running: true,
      review_auth_enforced: false,
      pretrained_detector_limitations: 'COCO only',
    });

    wrapWithProviders(<UploadPage />);
    expect(await screen.findByText(/Video Ingestion & Processing Workspace/i)).toBeInTheDocument();

    const fpsInput = screen.getByLabelText(/Sampling Rate \(FPS\)/i) as HTMLInputElement;
    const framesInput = screen.getByLabelText(/Max Sampled Frames/i) as HTMLInputElement;
    const confInput = screen.getByLabelText(/Detection Confidence/i) as HTMLInputElement;

    expect(Number(fpsInput.value)).toBe(4.0);
    expect(Number(framesInput.value)).toBe(24);
    expect(Number(confInput.value)).toBe(0.20);
  });
});
