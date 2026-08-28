import { CheckCircle2, RotateCcw } from "lucide-react";
import type { CaptureResponse } from "@/lib/types";

function formatDateTime(iso: string): string {
  return new Date(iso).toLocaleString("es-CO", {
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

const BRAND_COLORS: Record<string, string> = {
  Sika: "#c62828",
  Sista: "#00897b",
  Afix: "#6a1b9a",
  Topex: "#1565c0",
  Pattex: "#212121",
  Soudal: "#2e7d32",
  "Pega Stic": "#ef6c00",
  sin_clasificar: "#9e9e9e",
};

function brandColor(brand: string): string {
  return BRAND_COLORS[brand] ?? "#9e9e9e";
}

export function ResultScreen({
  photoUrl,
  data,
  onReset,
}: {
  photoUrl: string;
  data: CaptureResponse;
  onReset: () => void;
}) {
  const { results, detections, capture, brand_share: brandShare, run_metadata: runMetadata } = data;
  const meanConfidence = results.confidence_stats.mean;
  const brandEntries = Object.entries(brandShare.by_brand);
  const producerEntries = Object.entries(brandShare.by_producer);

  return (
    <>
      <h1 className="screen-title">Resultado del análisis</h1>
      <p className="screen-sub">Conteo y participación por marca en el estante.</p>

      <div className="photo-frame">
        <img src={photoUrl} alt="Góndola capturada" />
        <span className="photo-tag">Vista SOS</span>
        {detections.map((det) => {
          const [cx, cy, w, h] = det.bbox_normalized_cxcywh;
          const color = brandColor(det.brand);
          return (
            <span
              key={det.id}
              className="det-box"
              style={{
                left: `${(cx - w / 2) * 100}%`,
                top: `${(cy - h / 2) * 100}%`,
                width: `${w * 100}%`,
                height: `${h * 100}%`,
                borderColor: color,
                boxShadow: `0 0 0 1px rgba(255,255,255,0.5)`,
              }}
            />
          );
        })}
      </div>

      <div className="count-card">
        <span className="num mono">{results.total_products_detected}</span>
        <span className="lbl">
          <b>
            <CheckCircle2 size={13} style={{ verticalAlign: -2, marginRight: 4, color: "var(--ok-text)" }} />
            productos detectados
          </b>
          <span>
            Detección por presencia física en estante.
            {meanConfidence !== null ? ` Confianza promedio ${Math.round(meanConfidence * 100)}%.` : ""}
          </span>
        </span>
      </div>

      <div className="meta-row">
        <div className="meta-item">
          <span className="k">Fecha / hora</span>
          <span className="v mono">{formatDateTime(runMetadata.run_at)}</span>
        </div>
        <div className="meta-item">
          <span className="k">Establecimiento</span>
          <span className="v">{capture.store_name}</span>
        </div>
      </div>

      <div className="brand-share">
        <b>Participación por marca</b>
        {brandEntries.map(([brand, entry]) => (
          <div className="brand-row" key={brand}>
            <span className="brand-label">
              <span className="brand-dot" style={{ background: brandColor(brand) }} />
              {brand}
            </span>
            <div className="brand-bar-track">
              <div className="brand-bar-fill" style={{ width: `${entry.share_pct}%`, background: brandColor(brand) }} />
            </div>
            <span className="brand-pct mono">{entry.share_pct}%</span>
          </div>
        ))}

        <div className="producer-summary">
          {producerEntries.map(([producer, entry]) => (
            <span key={producer} className="producer-chip">
              {producer} <b>{entry.share_pct}%</b>
            </span>
          ))}
        </div>
      </div>

      <div className="note">
        <b>Alcance</b>
        <ul>
          {results.known_limitations.map((limitation) => (
            <li key={limitation}>{limitation}</li>
          ))}
        </ul>
      </div>

      <button type="button" className="btn btn-primary" onClick={onReset} style={{ marginTop: 8 }}>
        <RotateCcw size={15} />
        Tomar otra foto (Reiniciar)
      </button>
    </>
  );
}
