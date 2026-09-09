"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

type Item = { id: string; aspect: number };
type Brand = "Henkel" | "Afix" | "Sika" | "Otros" | "no_se_lee";

const STORAGE_BASE =
  "https://wpcahcgqecyftesomqwt.supabase.co/storage/v1/object/public/review-crops";

const SLOTS = [1, 2, 3, 4, 5];
// Every 20th crop in the queue goes to everyone instead of to one person. Those
// overlapping answers are the only way to tell a careful reviewer from a fast
// one, and 5% overlap costs each person about eight minutes.
const CONTROL_EVERY = 20;

const BRANDS: { key: Brand; label: string; hint: string; klass: string }[] = [
  { key: "Henkel", label: "Henkel", hint: "Sista, Pattex, Loctite", klass: "bg-[#e1000f]" },
  { key: "Afix", label: "Afix", hint: "", klass: "bg-[#6a1b9a]" },
  { key: "Sika", label: "Sika", hint: "", klass: "bg-[#c62828]" },
  { key: "Otros", label: "Otros", hint: "Topex, Soudal, otra marca", klass: "bg-[#78716c]" },
  { key: "no_se_lee", label: "No se lee", hint: "no puedo leer la marca", klass: "bg-[#3f3f46]" },
];

function queueUrl(id: string) {
  return `${STORAGE_BASE}/queue/${encodeURIComponent(id)}.jpg`;
}

export default function Home() {
  const [slot, setSlot] = useState<number | null>(null);
  const [name, setName] = useState("");
  const [items, setItems] = useState<Item[] | null>(null);
  const [skip, setSkip] = useState<Set<string>>(new Set());
  const [cursor, setCursor] = useState(0);
  const [asked, setAsked] = useState<"product" | "brand">("product");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [stats, setStats] = useState({ product: 0, notProduct: 0 });
  const shownAt = useRef<number>(Date.now());

  const reviewerId = slot ? `p${slot}${name.trim() ? `_${name.trim().toLowerCase().replace(/\s+/g, "_")}` : ""}` : "";

  useEffect(() => {
    if (!slot) return;
    async function load() {
      try {
        const [itemsRes, doneRes] = await Promise.all([
          fetch("/items.json").then((r) => r.json()),
          fetch(`/api/review?reviewer=${encodeURIComponent(reviewerId)}`).then((r) => r.json()),
        ]);
        setItems(itemsRes as Item[]);
        setSkip(new Set([...(doneRes.mine ?? []), ...(doneRes.others ?? [])]));
      } catch {
        setError("No se pudo cargar la lista. Recargá la página.");
      }
    }
    load();
  }, [slot, reviewerId]);

  /**
   * Control crops first, then this person's fifth of the rest.
   *
   * Control first is deliberate: after roughly eight minutes everyone has
   * answered the same 150 crops, so their agreement can be checked before any
   * of them has spent hours on work that might have to be thrown away.
   */
  const queue = useMemo(() => {
    if (!items || !slot) return [];
    const control: Item[] = [];
    const mine: Item[] = [];
    items.forEach((it, i) => {
      if (skip.has(it.id)) return;
      if (i % CONTROL_EVERY === 0) control.push(it);
      else if (i % SLOTS.length === slot - 1) mine.push(it);
    });
    return [...control, ...mine];
  }, [items, slot, skip]);

  const current = queue[cursor];
  const isControl = useMemo(() => {
    if (!items || !current) return false;
    return items.findIndex((it) => it.id === current.id) % CONTROL_EVERY === 0;
  }, [items, current]);

  const save = useCallback(
    async (isProduct: boolean, brand: Brand | null) => {
      if (!current || saving) return;
      setSaving(true);
      setError(null);
      try {
        const res = await fetch("/api/review", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            crop_id: current.id,
            reviewer_id: reviewerId,
            is_product: isProduct,
            brand,
            is_control: isControl,
            decision_ms: Date.now() - shownAt.current,
          }),
        });
        if (!res.ok) throw new Error("save failed");
        setStats((s) => ({
          product: s.product + (isProduct ? 1 : 0),
          notProduct: s.notProduct + (isProduct ? 0 : 1),
        }));
        setCursor((c) => c + 1);
        setAsked("product");
        shownAt.current = Date.now();
      } catch {
        setError("No se guardó (¿sin señal?). Tocá de nuevo.");
      } finally {
        setSaving(false);
      }
    },
    [current, saving, reviewerId, isControl],
  );

  // Keyboard shortcuts: the difference between 3 s and 6 s per crop over
  // thousands of crops is hours of somebody's afternoon.
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (!current) return;
      if (asked === "product") {
        if (e.key === "1") save(false, null);
        if (e.key === "2") setAsked("brand");
      } else {
        const idx = ["1", "2", "3", "4", "5"].indexOf(e.key);
        if (idx >= 0) save(true, BRANDS[idx].key);
        if (e.key === "Escape") setAsked("product");
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [asked, current, save]);

  if (!slot) {
    return (
      <main className="mx-auto flex min-h-dvh w-full max-w-md flex-col justify-center gap-6 px-5 py-8">
        <div>
          <h1 className="text-xl font-extrabold">Revisión de estantes</h1>
          <p className="mt-1.5 text-sm text-muted">
            Vas a ver fotos de góndola con un recuadro rojo. Por cada una decidís dos cosas:
            si lo marcado es un producto, y de qué marca es. Toma unos 30 minutos.
          </p>
        </div>
        <div>
          <p className="mb-2 text-[13px] font-bold">¿Qué número te tocó?</p>
          <div className="grid grid-cols-5 gap-2">
            {SLOTS.map((s) => (
              <button
                key={s}
                onClick={() => setSlot(s)}
                className="rounded-xl border border-line bg-paper py-4 text-lg font-extrabold transition hover:border-henkel-red hover:text-henkel-red"
              >
                {s}
              </button>
            ))}
          </div>
          <p className="mt-2 text-[12px] text-muted">
            Cada número recibe fotos distintas, así no repiten trabajo entre ustedes.
          </p>
        </div>
        <div>
          <label className="mb-1.5 block text-[13px] font-bold">Tu nombre (opcional)</label>
          <input
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="para saber quién revisó qué"
            className="w-full rounded-xl border border-line bg-paper px-3 py-2.5 text-sm outline-none focus:border-henkel-red"
          />
        </div>
      </main>
    );
  }

  if (!items) {
    return (
      <main className="flex min-h-dvh items-center justify-center px-4 text-center">
        <p className="text-sm text-muted">{error ?? "Cargando…"}</p>
      </main>
    );
  }

  if (!current) {
    return (
      <main className="mx-auto flex min-h-dvh w-full max-w-md flex-col items-center justify-center gap-3 px-5 text-center">
        <p className="text-2xl font-extrabold">¡Listo!</p>
        <p className="text-sm text-muted">
          Terminaste tu parte: {stats.product + stats.notProduct} revisadas
          {stats.notProduct > 0 ? `, ${stats.notProduct} marcadas como “no es producto”` : ""}.
        </p>
      </main>
    );
  }

  const done = stats.product + stats.notProduct;
  const pct = queue.length ? Math.round((100 * cursor) / queue.length) : 0;

  return (
    <main className="mx-auto flex min-h-dvh w-full max-w-md flex-col px-4 py-4">
      <header className="mb-3 flex items-center justify-between">
        <span className="flex items-center gap-2 text-[15px] font-extrabold">
          <span className="h-4 w-4 rounded bg-henkel-red" />
          Revisión
        </span>
        <span className="text-[12px] text-muted">
          {done} hechas · quedan {Math.max(queue.length - cursor, 0)}
        </span>
      </header>

      <div className="mb-3 h-1.5 overflow-hidden rounded-full bg-surface-2">
        <div className="h-full rounded-full bg-henkel-red transition-all" style={{ width: `${pct}%` }} />
      </div>

      <div className="overflow-hidden rounded-2xl border border-line bg-paper">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          key={current.id}
          src={queueUrl(current.id)}
          alt="Producto marcado en el estante"
          className="block w-full"
        />
      </div>

      {error && (
        <p className="mt-2 rounded-lg border border-bad-line bg-bad-bg px-3 py-2 text-[12.5px] text-bad-text">
          {error}
        </p>
      )}

      {asked === "product" ? (
        <div className="mt-4">
          <p className="mb-2 text-[13.5px] font-bold">¿Lo del recuadro rojo es un producto?</p>
          <div className="grid grid-cols-2 gap-2.5">
            <button
              disabled={saving}
              onClick={() => save(false, null)}
              className="rounded-xl border border-bad-line bg-bad-bg py-4 text-[15px] font-extrabold text-bad-text disabled:opacity-50"
            >
              No
              <span className="mt-0.5 block text-[11px] font-medium opacity-70">cartel, precio, caja</span>
            </button>
            <button
              disabled={saving}
              onClick={() => setAsked("brand")}
              className="rounded-xl border border-ok-line bg-ok-bg py-4 text-[15px] font-extrabold text-ok-text disabled:opacity-50"
            >
              Sí
              <span className="mt-0.5 block text-[11px] font-medium opacity-70">es un envase</span>
            </button>
          </div>
        </div>
      ) : (
        <div className="mt-4">
          <button onClick={() => setAsked("product")} className="mb-2 text-[12px] text-muted underline">
            ← volver
          </button>
          <p className="mb-2 text-[13.5px] font-bold">¿De qué marca es?</p>
          <div className="flex flex-col gap-2">
            {BRANDS.map((b) => (
              <button
                key={b.key}
                disabled={saving}
                onClick={() => save(true, b.key)}
                className="flex items-center gap-2.5 rounded-xl border border-line bg-paper px-3 py-3 text-left text-[14.5px] font-bold disabled:opacity-50"
              >
                <span className={`h-3.5 w-3.5 shrink-0 rounded-full ${b.klass}`} />
                {b.label}
                {b.hint && <span className="text-[11.5px] font-medium text-muted">· {b.hint}</span>}
              </button>
            ))}
          </div>
        </div>
      )}

      <p className="mt-3 text-center text-[11.5px] text-muted">
        Si dudás, elegí <b>No se lee</b> — es mejor que adivinar.
      </p>
    </main>
  );
}
