"use client";

import { useEffect, useState } from "react";
import { AlertTriangle, Plus } from "lucide-react";
import { ApiError, listCaptures } from "@/lib/api";
import type { CaptureListItem } from "@/lib/types";

function formatDateTime(iso: string): string {
  return new Date(iso).toLocaleString("es-CO", {
    day: "2-digit",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function HistoryScreen({ onNewCapture }: { onNewCapture: () => void }) {
  const [captures, setCaptures] = useState<CaptureListItem[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    listCaptures()
      .then((response) => {
        if (!cancelled) setCaptures(response.captures);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setError(err instanceof ApiError ? err.message : "No se pudo cargar el historial.");
      });
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <>
      <h1 className="screen-title">Historial de capturas</h1>
      <p className="screen-sub">Registro de auditorías de estante almacenadas.</p>

      {error && (
        <div className="error-box" style={{ display: "flex", gap: 8, alignItems: "flex-start" }}>
          <AlertTriangle size={16} style={{ flex: "none", marginTop: 1 }} />
          <span>{error}</span>
        </div>
      )}
      {!error && captures === null && <div className="info-box">Cargando…</div>}
      {!error && captures !== null && captures.length === 0 && (
        <div className="info-box">Todavía no hay capturas registradas.</div>
      )}

      {captures && captures.length > 0 && (
        <div>
          {captures.map((item) => (
            <div className="hist-row" key={item.session_id}>
              <div className="hist-left">
                {item.thumbnail_url ? (
                  // eslint-disable-next-line @next/next/no-img-element
                  <img className="hist-swatch" src={item.thumbnail_url} alt="" />
                ) : (
                  <div className="hist-swatch" />
                )}
                <div>
                  <div className="hist-name">{item.store_name}</div>
                  <div className="hist-when">{formatDateTime(item.captured_at)}</div>
                </div>
              </div>
              <div className="hist-count mono">{item.total_count} u.</div>
            </div>
          ))}
        </div>
      )}

      <button
        type="button"
        className="btn btn-primary"
        onClick={onNewCapture}
        style={{ marginTop: 18 }}
      >
        <Plus size={16} />
        Nueva auditoría de góndola
      </button>
    </>
  );
}
