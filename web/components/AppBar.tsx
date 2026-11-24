"use client";

import { ArrowLeft, History } from "lucide-react";

export function AppBar({
  inHistory,
  onToggleHistory,
}: {
  inHistory: boolean;
  onToggleHistory: () => void;
}) {
  return (
    <div className="appbar">
      <div className="brand">
        <span className="brand-shine-wrap">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src="/henkel-logo.png" alt="Henkel" className="brand-logo" />
        </span>
        <span className="brand-sep" aria-hidden="true">×</span>
        <span className="brand-shine-wrap is-eficacia">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src="/eficacia-logo.png" alt="Eficacia" className="brand-logo brand-logo-eficacia" />
        </span>
      </div>
      <div className="appbar-right">
        <button type="button" className="link-btn" onClick={onToggleHistory}>
          {inHistory ? (
            <>
              <ArrowLeft size={13} strokeWidth={2.5} />
              Volver
            </>
          ) : (
            <>
              <History size={13} strokeWidth={2.5} />
              Historial
            </>
          )}
        </button>
      </div>
    </div>
  );
}
