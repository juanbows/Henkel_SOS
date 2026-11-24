"use client";

import { useEffect, useState } from "react";

/**
 * Opening animation, shown once per app load. Built out of the same visual
 * language as the analysis screen (reticle brackets, the brand red) rather
 * than a generic spinner, because this app's whole premise is "read a shelf
 * fast" -- so the intro reads a tiny shelf of its own: a row of facing bars
 * rises like a share-of-shelf bar chart assembling itself inside a full-size
 * scan panel, then resolves into the two real marks behind this tool --
 * Henkel sliding in from the left, Eficacia from the right, meeting in the
 * middle -- since this is Henkel's brand built on Eficacia's in-store
 * execution, not a single-logo product.
 *
 * Total runtime is intentionally ~4s (BARS_MS + HOLD_MS + FADE_MS): long
 * enough to read as a deliberate intro rather than a flash, short enough
 * that nobody opening the app twice in a row feels like it's in their way.
 */
const BARS_MS = 1900;
const HOLD_MS = 1700;
const FADE_MS = 400;

const BARS = [34, 58, 42, 76, 50, 64, 38, 70, 46];

export function SplashScreen({ onDone }: { onDone: () => void }) {
  const [phase, setPhase] = useState<"bars" | "mark" | "leaving">("bars");

  useEffect(() => {
    const t1 = setTimeout(() => setPhase("mark"), BARS_MS);
    const t2 = setTimeout(() => setPhase("leaving"), BARS_MS + HOLD_MS);
    const t3 = setTimeout(onDone, BARS_MS + HOLD_MS + FADE_MS);
    return () => [t1, t2, t3].forEach(clearTimeout);
  }, [onDone]);

  return (
    <div className={`splash${phase === "leaving" ? " is-leaving" : ""}`} role="status" aria-label="Cargando Henkel SOS">
      <div className="splash-panel">
        <span className="splash-bracket tl" aria-hidden="true" />
        <span className="splash-bracket tr" aria-hidden="true" />
        <span className="splash-bracket bl" aria-hidden="true" />
        <span className="splash-bracket br" aria-hidden="true" />

        <div className={`splash-bars${phase !== "bars" ? " is-done" : ""}`} aria-hidden="true">
          {BARS.map((h, i) => (
            <span
              key={i}
              className="splash-bar"
              style={{ ["--bar-h" as string]: `${h}%`, animationDelay: `${100 + i * 75}ms` }}
            />
          ))}
          <span className="splash-bars-base" aria-hidden="true" />
        </div>

        <div className={`splash-partners${phase !== "bars" ? " is-in" : ""}`}>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src="/henkel-logo.png" alt="Henkel" className="splash-logo splash-logo-henkel" />
          <span className="splash-x" aria-hidden="true">×</span>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src="/eficacia-logo.png" alt="Eficacia" className="splash-logo splash-logo-eficacia" />
        </div>
      </div>

      <div className={`splash-info${phase !== "bars" ? " is-in" : ""}`}>
        <span className="badge">SOS v1</span>
        <h1 className="splash-title">Henkel × Eficacia</h1>
        <p className="splash-tagline">Share of shelf, con eficacia.</p>
        <p className="splash-desc">
          Conteo automático y participación por marca en góndolas de adhesivos y selladores.
        </p>
      </div>
    </div>
  );
}
