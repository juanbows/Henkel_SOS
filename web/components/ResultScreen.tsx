import { CheckCircle2, Lock, RotateCcw } from "lucide-react";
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

export function ResultScreen({
  photoUrl,
  data,
  onReset,
}: {
  photoUrl: string;
  data: CaptureResponse;
  onReset: () => void;
}) {
  const { results, detections, capture, run_metadata: runMetadata } = data;
  const meanConfidence = results.confidence_stats.mean;

  return (
    <>
      <h1 className="screen-title">Resultado del análisis</h1>
      <p className="screen-sub">V1: conteo por presencia de producto.</p>

      <div className="photo-frame">
        <img src={photoUrl} alt="Góndola capturada" />
        <span className="photo-tag">Vista SOS v1</span>
        {detections.map((det) => {
          const [cx, cy, w, h] = det.bbox_normalized_cxcywh;
          return (
            <span
              key={det.id}
              className="det-box"
              style={{
                left: `${(cx - w / 2) * 100}%`,
                top: `${(cy - h / 2) * 100}%`,
                width: `${w * 100}%`,
                height: `${h * 100}%`,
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

      <div className="note">
        <b>Alcance v1</b>
        <ul>
          {results.known_limitations.map((limitation) => (
            <li key={limitation}>{limitation}</li>
          ))}
        </ul>
      </div>

      <div className="soon-card">
        <Lock size={16} className="icon" />
        <div>
          <b>Identificación por marca y SKU</b>
          <p>Próximamente en v2 — esta versión solo cuenta presencia, sin distinguir producto.</p>
        </div>
      </div>

      <button type="button" className="btn btn-primary" onClick={onReset} style={{ marginTop: 8 }}>
        <RotateCcw size={15} />
        Tomar otra foto (Reiniciar)
      </button>
    </>
  );
}
