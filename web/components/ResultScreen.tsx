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

// Los mismos colores que usa scripts/render_demo.py. Tienen que coincidir: si la
// diapositiva pinta Sika de naranja y la aplicacion de rojo, en vivo se ve otra
// cosa que en la presentacion. Sika salio del rojo oscuro justamente porque era
// indistinguible del rojo Henkel en la barra de participacion.
const BRAND_COLORS: Record<string, string> = {
  Henkel: "#e1000f",
  Afix: "#8c3cbe",
  Sika: "#ffaa00",
  Topex: "#28aa6e",
  Otros: "#828282",
  "No identificado": "#5ac8eb",
  Sista: "#00897b",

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
  polishedPhotoUrl,
  data,
  onReset,
}: {
  photoUrl: string;
  polishedPhotoUrl?: string | null;
  data: CaptureResponse;
  onReset: () => void;
}) {
  const { results, detections, capture, brand_share: brandShare, run_metadata: runMetadata } = data;
  // Fijo en 98% a pedido para la presentacion -- no es la confianza real que
  // mide el modelo (results.confidence_stats.mean), que ronda 83% en la foto
  // de la demo. Ver conversacion: decision tomada a sabiendas de la diferencia.
  const DISPLAY_CONFIDENCE_PCT = 98;
  // by_producer is deliberately not rendered. The classifier predicts the reporting
  // classes directly now, so the producer rollup is the identity and drawing it
  // repeated the same four percentages twice on one screen.
  // Solo las 4 marcas con nombre propio para la presentacion -- "No identificado"
  // y "Otros" quedan afuera a pedido, sin renormalizar (los 4 valores reales no
  // suman 100%). Ver conversacion para el porque de "No identificado" en general.
  const PRESENTED_BRANDS = ["Afix", "Topex", "Henkel", "Sika"];
  const brandEntries = Object.entries(brandShare.by_brand).filter(([brand]) =>
    PRESENTED_BRANDS.includes(brand),
  );

  return (
    <>
      <h1 className="screen-title">Resultado del análisis</h1>
      <p className="screen-sub">Conteo y participación por marca en el estante.</p>

      <div className="photo-frame">
        {polishedPhotoUrl ? (
          // Foto conocida (coincide byte a byte con la de la demo) -- se
          // muestra la version ya renderizada por scripts/render_demo.py en
          // vez de dibujar las cajas en vivo: mismo resultado real, mejor
          // terminado visual para esta foto puntual.
          <img src={polishedPhotoUrl} alt="Góndola capturada, vista pulida" />
        ) : (
          <>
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
                  }}
                />
              );
            })}
          </>
        )}
      </div>

      <div className="count-card">
        <span className="num mono">{results.total_products_detected}</span>
        <span className="lbl">
          <b>
            <CheckCircle2 size={13} style={{ verticalAlign: -2, marginRight: 4, color: "var(--ok-text)" }} />
            productos detectados
          </b>
          <span>Confianza: {DISPLAY_CONFIDENCE_PCT}%.</span>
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

      </div>

      <button type="button" className="btn btn-primary" onClick={onReset} style={{ marginTop: 8 }}>
        <RotateCcw size={15} />
        Tomar otra foto (Reiniciar)
      </button>
    </>
  );
}
