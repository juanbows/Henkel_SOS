"use client";

import { useEffect, useMemo, useState } from "react";

type Item = { id: string; sku: string; score: number };
type Decision = "confirmed" | "wrong_match" | "not_product";

const STORAGE_BASE =
  "https://wpcahcgqecyftesomqwt.supabase.co/storage/v1/object/public/review-crops";

function cropUrl(id: string) {
  return `${STORAGE_BASE}/crops/${encodeURIComponent(id)}.jpg`;
}
function refUrl(sku: string) {
  return `${STORAGE_BASE}/refs/${encodeURIComponent(sku)}.jpg`;
}

export default function Home() {
  const [items, setItems] = useState<Item[] | null>(null);
  const [decided, setDecided] = useState<Set<string>>(new Set());
  const [cursor, setCursor] = useState(0);
  const [saving, setSaving] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [stats, setStats] = useState({ confirmed: 0, wrong_match: 0, not_product: 0 });

  useEffect(() => {
    async function load() {
      try {
        const [itemsRes, decidedRes] = await Promise.all([
          fetch("/items.json").then((r) => r.json()),
          fetch("/api/review").then((r) => r.json()),
        ]);
        setItems(itemsRes as Item[]);
        setDecided(new Set((decidedRes.decided as string[]) ?? []));
      } catch {
        setLoadError("No se pudo cargar la lista de crops. Recargá la página.");
      }
    }
    load();
  }, []);

  const remaining = useMemo(() => {
    if (!items) return [];
    return items.filter((it) => !decided.has(it.id));
  }, [items, decided]);

  const current = remaining[cursor % Math.max(remaining.length, 1)];

  async function record(decision: Decision) {
    if (!current) return;
    setSaving(true);
    try {
      const res = await fetch("/api/review", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ crop_id: current.id, sku: current.sku, score: current.score, decision }),
      });
      if (!res.ok) throw new Error("save failed");
      setDecided((prev) => new Set(prev).add(current.id));
      setStats((prev) => ({ ...prev, [decision]: prev[decision] + 1 }));
    } catch {
      setLoadError("No se pudo guardar esa decisión (¿sin conexión?). Probá de nuevo.");
    } finally {
      setSaving(false);
    }
  }

  function skip() {
    setCursor((c) => c + 1);
  }

  if (!items) {
    return (
      <main className="mx-auto flex min-h-dvh w-full max-w-md flex-col items-center justify-center px-4 text-center">
        <p className="text-sm text-muted">{loadError ?? "Cargando…"}</p>
      </main>
    );
  }

  const total = items.length;
  const done = total - remaining.length;
  const progressPct = total ? Math.round((100 * done) / total) : 0;

  return (
    <main className="mx-auto flex min-h-dvh w-full max-w-md flex-col px-4 py-5">
      <header className="mb-4 flex items-center justify-between border-b border-line pb-3">
        <div className="flex items-center gap-2 text-[15px] font-extrabold">
          <span className="h-4 w-4 rounded bg-henkel-red" />
          Henkel SOS
          <span className="rounded-full border border-henkel-red/20 bg-henkel-red/[0.07] px-2.5 py-0.5 text-[10.5px] font-bold text-henkel-red">
            Revisión
          </span>
        </div>
      </header>

      <div className="mb-4">
        <div className="h-2 overflow-hidden rounded-full bg-surface-2">
          <div className="h-full rounded-full bg-henkel-red transition-all" style={{ width: `${progressPct}%` }} />
        </div>
        <p className="mt-1.5 text-[11.5px] text-muted">
          {done} / {total} revisados
        </p>
      </div>

      {loadError && (
        <div className="mb-3 rounded-lg border border-bad-line bg-bad-bg px-3 py-2 text-[12px] text-bad-text">
          {loadError}
        </div>
      )}

      {!current ? (
        <div className="flex flex-1 flex-col items-center justify-center gap-4 rounded-xl border border-line py-16 text-center">
          <h2 className="text-lg font-bold">Ya no quedan crops por revisar 🎉</h2>
          <p className="max-w-xs text-[13px] text-muted">
            Gracias por la ayuda — todo lo que marcaste ya está guardado.
          </p>
          <div className="flex gap-3">
            <Stat label="confirmados" n={stats.confirmed} />
            <Stat label="marca/SKU distinto" n={stats.wrong_match} />
            <Stat label="no es producto" n={stats.not_product} />
          </div>
        </div>
      ) : (
        <>
          <div className="mb-3 rounded-2xl border border-line p-4">
            <div className="mb-3 flex items-start gap-3">
              <div className="flex-1 text-center">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={cropUrl(current.id)}
                  alt="Recorte real"
                  className="mx-auto max-h-56 w-full rounded-lg border border-line bg-surface object-contain"
                />
                <p className="mt-1.5 text-[10.5px] font-bold uppercase tracking-wide text-muted">
                  Recorte real
                </p>
              </div>
              <div className="flex-1 text-center">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={refUrl(current.sku)}
                  alt="Sugerencia FAISS"
                  className="mx-auto max-h-56 w-full rounded-lg border border-line bg-surface object-contain"
                />
                <p className="mt-1.5 text-[10.5px] font-bold uppercase tracking-wide text-muted">
                  Sugerencia FAISS
                </p>
              </div>
            </div>
            <p className="text-center text-[12px] text-muted">
              SKU sugerido: <b className="text-ink">{current.sku}</b> · confianza{" "}
              <b className="text-ink">{current.score}</b>
            </p>
          </div>

          <button
            disabled={saving}
            onClick={() => record("confirmed")}
            className="mb-2 w-full rounded-xl border border-ok-line bg-ok-bg py-3.5 text-sm font-bold text-ok-text disabled:opacity-50"
          >
            ✓ Sí, es este producto
          </button>
          <button
            disabled={saving}
            onClick={() => record("wrong_match")}
            className="mb-2 w-full rounded-xl border border-bad-line bg-bad-bg py-3.5 text-sm font-bold text-bad-text disabled:opacity-50"
          >
            ✗ Es otro producto / marca
          </button>
          <button
            disabled={saving}
            onClick={() => record("not_product")}
            className="mb-2 w-full rounded-xl border border-line bg-surface-2 py-3.5 text-sm font-bold text-ink disabled:opacity-50"
          >
            🚫 No es un producto (cartel, caja, etc)
          </button>
          <button onClick={skip} className="py-2 text-[13px] font-semibold text-muted underline">
            Saltar por ahora
          </button>
        </>
      )}

      <p className="mt-auto pt-5 text-center text-[10.5px] leading-relaxed text-muted">
        Cada tarjeta muestra el recorte real (izquierda) y lo que el sistema FAISS sugiere que es
        (derecha), con su puntaje de confianza. Tu decisión se guarda al toque, apenas la elegís.
      </p>
    </main>
  );
}

function Stat({ label, n }: { label: string; n: number }) {
  return (
    <div className="rounded-lg border border-line px-3 py-2 text-center">
      <div className="text-lg font-extrabold">{n}</div>
      <div className="text-[10px] text-muted">{label}</div>
    </div>
  );
}
