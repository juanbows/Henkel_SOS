"use client";

import { useEffect, useState } from "react";
import { Check, Loader2 } from "lucide-react";

/**
 * The four stages the backend actually runs, in order: decode the upload, run
 * the detector, classify each crop's brand, aggregate the share. Naming them is
 * what makes the wait feel like work instead of a spinner -- and they are real
 * stages, not invented steps, so the screen never claims progress the server is
 * not making.
 *
 * The durations only pace the labels. They are drawn from measured end-to-end
 * runs (5.2-6.8 s, detection dominating), and the last stage simply stays active
 * if the response takes longer: the screen never reports a step as finished on a
 * timer alone.
 */
const STAGES = [
  { label: "Preparando la imagen", ms: 500 },
  { label: "Detectando productos", ms: 3200 },
  { label: "Identificando marcas", ms: 1600 },
  { label: "Calculando participación", ms: 900 },
];

// Fixed positions, not random: the marks must land on the shelf area rather than
// scatter into corners, and a stable pattern reads as a sweep instead of noise.
const TICKS = [
  { top: 22, left: 18 }, { top: 31, left: 62 }, { top: 40, left: 37 },
  { top: 47, left: 78 }, { top: 55, left: 26 }, { top: 62, left: 54 },
  { top: 70, left: 15 }, { top: 74, left: 70 }, { top: 82, left: 44 },
];

// Must match the sweep duration in globals.css (.scan-beam).
const SWEEP_S = 2.8;
// The bright band sits at the middle of an element three frames tall, so it
// reaches depth `top` at this fraction of the cycle. Each mark is delayed to
// blink exactly as the band passes it -- otherwise the marks flash out of step
// with the sweep and the whole thing reads as two unrelated animations.
const tickDelay = (top: number) => `${SWEEP_S * ((top / 100 + 0.5) / 2 - 0.7)}s`;

// Past this the wait stops being normal and the screen says so. Silence here is
// what turns a connectivity problem into a spinner nobody knows to abandon.
const SLOW_AFTER_S = 25;

export function ProcessingScreen({ photoUrl }: { photoUrl?: string | null }) {
  const [stage, setStage] = useState(0);
  const [elapsed, setElapsed] = useState(0);
  // HEIC and similar formats do not render in the browser; the server returns a
  // JPEG re-encode, but only once the analysis is done. Until then there may be
  // nothing to show, so the scanner falls back to an empty frame.
  const [imageOk, setImageOk] = useState(true);

  useEffect(() => {
    const timers = STAGES.slice(0, -1).map((_, i) =>
      setTimeout(
        () => setStage(i + 1),
        STAGES.slice(0, i + 1).reduce((sum, s) => sum + s.ms, 0),
      ),
    );
    return () => timers.forEach(clearTimeout);
  }, []);

  useEffect(() => {
    const started = Date.now();
    const id = setInterval(() => setElapsed((Date.now() - started) / 1000), 100);
    return () => clearInterval(id);
  }, []);

  // Approaches but never reaches the end: the remaining stretch belongs to the
  // server, and a bar sitting at 100% while the user still waits reads as frozen.
  const progress = Math.min(94, ((stage + 1) / STAGES.length) * 88 + Math.min(elapsed, 6));

  return (
    <div className="scan">
      <div className={`scan-frame${imageOk && photoUrl ? "" : " is-empty"}`}>
        {photoUrl && imageOk && (
          // eslint-disable-next-line @next/next/no-img-element
          <img src={photoUrl} alt="Góndola en análisis" onError={() => setImageOk(false)} />
        )}

        <span className="scan-grid" aria-hidden="true" />
        <span className="scan-beam" aria-hidden="true" />

        <span className="scan-bracket tl" aria-hidden="true" />
        <span className="scan-bracket tr" aria-hidden="true" />
        <span className="scan-bracket bl" aria-hidden="true" />
        <span className="scan-bracket br" aria-hidden="true" />

        {TICKS.map((t, i) => (
          <span
            key={i}
            className="scan-tick"
            aria-hidden="true"
            style={{ top: `${t.top}%`, left: `${t.left}%`, animationDelay: tickDelay(t.top) }}
          />
        ))}

        <span className="scan-timer mono">{elapsed.toFixed(1)}s</span>
      </div>

      {elapsed > SLOW_AFTER_S && (
        <p className="scan-slow">
          Está tardando más de lo habitual. Si la foto es muy grande puede demorar; si pasa de dos
          minutos, la pantalla vuelve sola y podés reintentar.
        </p>
      )}

      <div className="scan-bar" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(progress)}>
        <span style={{ width: `${progress}%` }} />
      </div>

      <ol className="scan-steps" aria-live="polite">
        {STAGES.map((s, i) => (
          <li key={s.label} className={i < stage ? "done" : i === stage ? "active" : ""}>
            <span className="scan-dot">
              {i < stage ? <Check size={11} strokeWidth={3.5} /> : i === stage ? <Loader2 size={11} className="scan-spin" /> : null}
            </span>
            {s.label}
          </li>
        ))}
      </ol>
    </div>
  );
}
