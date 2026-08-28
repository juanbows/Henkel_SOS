// Mirrors the JSON contract returned by src/facings/app/api.py exactly —
// keep these in sync with that file, not the other way around.

export interface Detection {
  id: number;
  class_name: string;
  confidence: number;
  /** [center_x, center_y, width, height], each normalized 0-1 against the image. */
  bbox_normalized_cxcywh: [number, number, number, number];
  /** Bootstrap brand classifier output — see run_metadata for accuracy caveats. */
  brand: string;
  brand_confidence: number;
}

export interface ConfidenceStats {
  min: number | null;
  max: number | null;
  mean: number | null;
}

export interface ShareEntry {
  count: number;
  share_pct: number;
}

export interface BrandShare {
  by_brand: Record<string, ShareEntry>;
  by_producer: Record<string, ShareEntry>;
}

export interface CaptureResponse {
  capture: {
    session_id: string;
    session_code: string;
    photo_id: string;
    store_id: string;
    store_name: string;
    captured_at: string;
  };
  run_metadata: {
    run_at: string;
    model_weights: string;
    model_round: string;
    model_class_scheme: string;
    inference_params: { imgsz: number; conf_threshold: number; augment_tta: boolean };
  };
  image: { width: number; height: number };
  results: {
    total_products_detected: number;
    confidence_stats: ConfidenceStats;
    known_limitations: string[];
  };
  detections: Detection[];
  brand_share: BrandShare;
  /** Set only for formats the browser can't render directly (HEIC/HEIF) --
   * a JPEG re-encode of the same photo, base64, to use instead of the raw
   * file's object URL (which silently renders as 0x0 for those formats). */
  preview_image_base64: string | null;
}

export interface CaptureListItem {
  session_id: string;
  session_code: string;
  store_name: string;
  captured_at: string;
  total_count: number;
  thumbnail_url: string | null;
}

export interface CaptureListResponse {
  captures: CaptureListItem[];
}

export interface ApiErrorBody {
  detail?: string;
}
