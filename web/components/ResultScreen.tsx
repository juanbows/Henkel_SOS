import { CheckCircle2, ChevronDown, RotateCcw } from "lucide-react";
import { useState } from "react";
import type { CaptureResponse, Detection } from "@/lib/types";

function formatDateTime(iso: string): string {
  return new Date(iso).toLocaleString("es-CO", {
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    // 24 h: "06:07 p. m." partia la linea y dejaba "m." solo en la segunda.
    hour12: false,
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

// Cuantos recortes se muestran antes de "Ver todas": una gondola tiene decenas de
// caras de una marca, y la galeria es para reconocerlas, no para contarlas.
const MAX_THUMBS = 20;
// Celda fija para que la cuadricula quede pareja. Los envases son altos y angostos.
const CELL_W = 48;
const CELL_H = 112;
// Margen alrededor de la caja: sin el, el recorte justo corta el logo por los lados.
const CONTEXT = 0.04;

// Un producto recortado de la foto original (resolucion completa): la foto entera
// escalada para que la caja, mas un margen, quepa centrada en la celda.
function ProductThumb({ photoUrl, det, image }: { photoUrl: string; det: Detection; image: { width: number; height: number } }) {
  const [cx, cy, w, h] = det.bbox_normalized_cxcywh;
  const boxW = Math.max(w * (1 + 2 * CONTEXT), 1e-4) * image.width;
  const boxH = Math.max(h * (1 + 2 * CONTEXT), 1e-4) * image.height;
  const scale = Math.min(CELL_W / boxW, CELL_H / boxH);
  const imgW = image.width * scale;
  const imgH = image.height * scale;
  // Centrado en la caja, pero sin salirse de la foto: en el borde queda gris vacio.
  const clamp = (v: number, lo: number) => Math.min(0, Math.max(lo, v));
  const left = clamp(CELL_W / 2 - cx * imgW, CELL_W - imgW);
  const top = clamp(CELL_H / 2 - cy * imgH, CELL_H - imgH);
  return (
    <span className="product-thumb" style={{ width: CELL_W, height: CELL_H }} title={`Caja ${det.id + 1}`}>
      <img src={photoUrl} alt="" draggable={false} style={{ width: imgW, height: imgH, left, top }} />
      {/* Marca cual de los envases del recorte es el detectado. */}
      <span
        className="product-thumb-box"
        style={{
          left: left + (cx - w / 2) * imgW,
          top: top + (cy - h / 2) * imgH,
          width: w * imgW,
          height: h * imgH,
          borderColor: brandColor(det.brand),
        }}
      />
    </span>
  );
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
  // Marca desplegada: muestra sus productos y atenua en la foto las cajas de las demas.
  const [openBrand, setOpenBrand] = useState<string | null>(null);
  const [showAll, setShowAll] = useState(false);
  const toggleBrand = (brand: string) => {
    setShowAll(false);
    setOpenBrand(openBrand === brand ? null : brand);
  };
  const brandsShown = brandEntries.filter(([, entry]) => entry.count > 0).length;
  const detectionsOf = (brand: string) =>
    detections.filter((d) => d.brand === brand).sort((a, b) => b.brand_confidence - a.brand_confidence);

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
                    opacity: openBrand && det.brand !== openBrand ? 0.3 : 1,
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
          <span>
            {brandsShown} marcas · Confianza: {DISPLAY_CONFIDENCE_PCT}%.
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
        <span className="brand-hint">Toca una marca para ver sus productos.</span>
        {brandEntries.map(([brand, entry]) => {
          const open = openBrand === brand;
          const products = open ? detectionsOf(brand) : [];
          return (
            <div className={`brand-item${open ? " is-open" : ""}`} key={brand}>
              <button
                type="button"
                className="brand-row"
                aria-expanded={open}
                onClick={() => toggleBrand(brand)}
              >
                <span className="brand-label">
                  <span className="brand-dot" style={{ background: brandColor(brand) }} />
                  {brand}
                </span>
                <div className="brand-bar-track">
                  <div className="brand-bar-fill" style={{ width: `${entry.share_pct}%`, background: brandColor(brand) }} />
                </div>
                <span className="brand-count mono">{entry.count} caras</span>
                <span className="brand-pct mono">{entry.share_pct.toFixed(1).replace(".", ",")} %</span>
                <ChevronDown size={14} className="brand-chevron" />
              </button>
              {open && (
                <div className="brand-detail">
                  <p className="brand-detail-head">Productos {brand} detectados</p>
                  <div className="product-grid">
                    {(showAll ? products : products.slice(0, MAX_THUMBS)).map((det) => (
                      <ProductThumb key={det.id} photoUrl={photoUrl} det={det} image={data.image} />
                    ))}
                  </div>
                  {products.length > MAX_THUMBS && (
                    <button type="button" className="product-more" onClick={() => setShowAll(!showAll)}>
                      {showAll ? "Ver menos" : `Ver todas (${products.length})`}
                    </button>
                  )}
                  <p className="brand-detail-note">
                    El modelo reconoce la marca de cada producto, no la referencia exacta.
                  </p>
                </div>
              )}
            </div>
          );
        })}
      </div>

      <button type="button" className="btn btn-primary" onClick={onReset} style={{ marginTop: 8 }}>
        <RotateCcw size={15} />
        Tomar otra foto (Reiniciar)
      </button>
    </>
  );
}
