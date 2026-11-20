import React from 'react';
import type { JobSampledTimelineEntry, ProductObservation } from '../types/api';

export interface ContainedVideoLayout {
  offsetX: number;
  offsetY: number;
  renderedWidth: number;
  renderedHeight: number;
  scaleX: number;
  scaleY: number;
}

export interface RenderedBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface SampledSyncResult {
  isOnSampledFrame: boolean;
  activeFrameIndex: number | null;
  activeTimestampSec: number | null;
  nearestFrameIndex: number | null;
  nearestTimestampSec: number | null;
  deltaSec: number;
}

/**
 * Compute rendered content rectangle inside an `object-contain` `<video>` or `<img>` element,
 * accurately accounting for horizontal or vertical letterboxing.
 */
export function computeContainedVideoBox(
  naturalWidth: number,
  naturalHeight: number,
  containerWidth: number,
  containerHeight: number
): ContainedVideoLayout {
  if (naturalWidth <= 0 || naturalHeight <= 0 || containerWidth <= 0 || containerHeight <= 0) {
    return {
      offsetX: 0,
      offsetY: 0,
      renderedWidth: containerWidth,
      renderedHeight: containerHeight,
      scaleX: 1,
      scaleY: 1,
    };
  }
  const scale = Math.min(containerWidth / naturalWidth, containerHeight / naturalHeight);
  const renderedWidth = naturalWidth * scale;
  const renderedHeight = naturalHeight * scale;
  const offsetX = (containerWidth - renderedWidth) / 2;
  const offsetY = (containerHeight - renderedHeight) / 2;

  return {
    offsetX,
    offsetY,
    renderedWidth,
    renderedHeight,
    scaleX: scale,
    scaleY: scale,
  };
}

/**
 * Map a persisted native-pixel bounding box into rendered container coordinates.
 */
export function mapBboxToRendered(
  bbox: { bbox_x1: number; bbox_y1: number; bbox_x2: number; bbox_y2: number },
  layout: ContainedVideoLayout
): RenderedBox {
  return {
    x: layout.offsetX + bbox.bbox_x1 * layout.scaleX,
    y: layout.offsetY + bbox.bbox_y1 * layout.scaleY,
    width: Math.max(2, (bbox.bbox_x2 - bbox.bbox_x1) * layout.scaleX),
    height: Math.max(2, (bbox.bbox_y2 - bbox.bbox_y1) * layout.scaleY),
  };
}

/**
 * Synchronize video playback time to persisted sampled frames ONLY.
 * Never fabricates or interpolates detections for unsampled frames.
 */
export function findSynchronizedSampledFrame(
  timeline: JobSampledTimelineEntry[],
  currentTimeSec: number,
  toleranceSec?: number
): SampledSyncResult {
  if (!timeline || timeline.length === 0) {
    return {
      isOnSampledFrame: false,
      activeFrameIndex: null,
      activeTimestampSec: null,
      nearestFrameIndex: null,
      nearestTimestampSec: null,
      deltaSec: Infinity,
    };
  }

  let nearest = timeline[0];
  let minDelta = Math.abs(timeline[0].timestamp_sec - currentTimeSec);

  for (let i = 1; i < timeline.length; i += 1) {
    const d = Math.abs(timeline[i].timestamp_sec - currentTimeSec);
    if (d < minDelta) {
      minDelta = d;
      nearest = timeline[i];
    }
  }

  let effectiveTolerance = toleranceSec;
  if (effectiveTolerance === undefined) {
    if (timeline.length >= 2) {
      const avgStep =
        (timeline[timeline.length - 1].timestamp_sec - timeline[0].timestamp_sec) /
        Math.max(1, timeline.length - 1);
      effectiveTolerance = Math.min(0.45, Math.max(0.16, avgStep * 0.35));
    } else {
      effectiveTolerance = 0.35;
    }
  }

  const isOnSampledFrame = minDelta <= effectiveTolerance;
  return {
    isOnSampledFrame,
    activeFrameIndex: isOnSampledFrame ? nearest.frame_index : null,
    activeTimestampSec: isOnSampledFrame ? nearest.timestamp_sec : null,
    nearestFrameIndex: nearest.frame_index,
    nearestTimestampSec: nearest.timestamp_sec,
    deltaSec: minDelta,
  };
}

interface VideoOverlayCanvasProps {
  observations: ProductObservation[];
  naturalWidth: number;
  naturalHeight: number;
  containerWidth: number;
  containerHeight: number;
  selectedObservationId?: number | null;
  showContextObjects: boolean;
  onSelectObservation: (obs: ProductObservation) => void;
}

export const VideoOverlayCanvas: React.FC<VideoOverlayCanvasProps> = ({
  observations,
  naturalWidth,
  naturalHeight,
  containerWidth,
  containerHeight,
  selectedObservationId,
  showContextObjects,
  onSelectObservation,
}) => {
  if (containerWidth <= 0 || containerHeight <= 0 || naturalWidth <= 0 || naturalHeight <= 0) {
    return null;
  }

  const layout = computeContainedVideoBox(
    naturalWidth,
    naturalHeight,
    containerWidth,
    containerHeight
  );

  const visibleObs = showContextObjects
    ? observations
    : observations.filter((o) => o.is_coco_product_candidate);

  return (
    <svg
      data-testid="video-overlay-svg"
      viewBox={`0 0 ${containerWidth} ${containerHeight}`}
      className="absolute inset-0 w-full h-full pointer-events-none select-none"
    >
      {visibleObs.map((obs) => {
        const rect = mapBboxToRendered(obs, layout);
        const isSelected = obs.id === selectedObservationId;
        const isCandidate = obs.is_coco_product_candidate;

        const stroke = isSelected
          ? '#22d3ee'
          : isCandidate
          ? '#34d399'
          : '#f59e0b';
        const fill = isSelected
          ? 'rgba(34, 211, 238, 0.14)'
          : isCandidate
          ? 'rgba(52, 211, 153, 0.08)'
          : 'rgba(245, 158, 11, 0.06)';
        const labelText = `#T${obs.track_id ?? obs.id} · ${obs.coco_class_name} ${(
          obs.detection_confidence * 100
        ).toFixed(0)}%${isCandidate ? '' : ' [Context]'}`;

        const labelY = rect.y >= 22 ? rect.y - 20 : rect.y + 2;
        const labelWidth = Math.min(240, Math.max(105, labelText.length * 6.5));

        return (
          <g
            key={obs.id}
            data-testid={`overlay-obs-${obs.id}`}
            className="pointer-events-auto cursor-pointer"
            onClick={(e) => {
              e.stopPropagation();
              onSelectObservation(obs);
            }}
          >
            <rect
              x={rect.x}
              y={rect.y}
              width={rect.width}
              height={rect.height}
              fill={fill}
              stroke={stroke}
              strokeWidth={isSelected ? 2.5 : 1.75}
              strokeDasharray={isCandidate ? undefined : '5 3'}
              rx={3}
            />
            <rect
              x={rect.x}
              y={labelY}
              width={labelWidth}
              height={18}
              fill="rgba(7, 11, 20, 0.88)"
              stroke={stroke}
              strokeWidth={1}
              rx={3}
            />
            <text
              x={rect.x + 5}
              y={labelY + 12.5}
              fill={isSelected ? '#67e8f9' : isCandidate ? '#a7f3d0' : '#fde68a'}
              fontSize="10.5"
              fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
              fontWeight="600"
            >
              {labelText}
            </text>
          </g>
        );
      })}
    </svg>
  );
};
