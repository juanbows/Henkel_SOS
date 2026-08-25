"""Human review UI for pending SKU crops.

Reads data/interim/crops/pending/manifest.csv, written by crop_detections.py
--suggest (which already ran the FAISS gallery lookup against every crop),
so each row carries a suggested_sku_id/score/status instead of a blank
slate. A human confirms, corrects, or rejects each crop here:

  confirmed / manual -> data/interim/crops/validated/<sku_id>/<file>
    (the shape build_gallery.py expects as input)
  not a product       -> data/interim/crops/rejected/<file>
    (false-positive detector boxes: posters, price tags, etc.)

The queue is simply "whatever file still exists in pending/" -- moving the
crop out on every decision keeps progress self-evident from the
filesystem, with no separate state to fall out of sync. Every decision is
also appended to validation_log.csv as an audit trail.
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from facings.data.build_gallery import load_skus

PENDING_DIR = Path("data/interim/crops/pending")
VALIDATED_DIR = Path("data/interim/crops/validated")
REJECTED_DIR = Path("data/interim/crops/rejected")
MANIFEST_PATH = PENDING_DIR / "manifest.csv"
LOG_PATH = Path("data/interim/crops/validation_log.csv")
SKUS_PATH = Path("data/raw/metadata/skus.csv")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

STATUS_RANK = {"predicted": 0, "low_confidence": 1, "unknown": 2}
STATUS_LABEL = {
    "predicted": "🟢 alta confianza",
    "low_confidence": "🟡 confianza baja",
    "unknown": "🔴 sin coincidencia",
}


@st.cache_data
def load_manifest() -> pd.DataFrame:
    df = pd.read_csv(MANIFEST_PATH, dtype=str)
    df["suggested_score"] = pd.to_numeric(df["suggested_score"], errors="coerce")
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")
    df["filename"] = df["crop_path"].apply(lambda p: Path(p).name)
    return df


@st.cache_data
def load_sku_catalog() -> pd.DataFrame:
    return load_skus(SKUS_PATH)


def sku_label(sku_id: str, catalog: pd.DataFrame) -> str:
    match = catalog.loc[catalog["sku_id"] == sku_id]
    if match.empty:
        return sku_id
    row = match.iloc[0]
    brand = row.get("brand") or ""
    name = row.get("product_name") or ""
    extra = " — ".join(p for p in [brand, name] if p and pd.notna(p))
    return f"{sku_id} ({extra})" if extra else sku_id


def existing_pending_filenames() -> set[str]:
    if not PENDING_DIR.exists():
        return set()
    return {p.name for p in PENDING_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS}


def build_queue(manifest: pd.DataFrame, existing: set[str], status_filter: str) -> pd.DataFrame:
    df = manifest[manifest["filename"].isin(existing)].copy()
    if status_filter != "Todos":
        df = df[df["suggested_status"] == status_filter]
    df["status_rank"] = df["suggested_status"].map(STATUS_RANK).fillna(3)
    df = df.sort_values(["status_rank", "suggested_score"], ascending=[True, False])
    return df.reset_index(drop=True)


def log_decision(row: pd.Series, decision: str, decided_sku_id: str) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_header = not LOG_PATH.exists()
    with LOG_PATH.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if write_header:
            writer.writerow([
                "image_id", "box_id", "filename", "decision", "decided_sku_id",
                "suggested_sku_id", "suggested_score", "suggested_status", "decided_at",
            ])
        writer.writerow([
            row["image_id"], row["box_id"], row["filename"], decision, decided_sku_id,
            row["suggested_sku_id"], row["suggested_score"], row["suggested_status"],
            datetime.now().astimezone().isoformat(),
        ])


def apply_decision(row: pd.Series, decision: str, decided_sku_id: str = "") -> None:
    source = PENDING_DIR / row["filename"]
    if decision == "rejected":
        dest_dir = REJECTED_DIR
    else:
        dest_dir = VALIDATED_DIR / decided_sku_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    source.rename(dest_dir / row["filename"])
    log_decision(row, decision, decided_sku_id)


def main() -> None:
    st.set_page_config(page_title="Henkel SOS — Revisión de crops", page_icon="🏷️", layout="centered")
    st.title("Revisión de crops por SKU")

    if not MANIFEST_PATH.exists():
        st.error(f"No se encontró {MANIFEST_PATH}. Corré crop_detections.py primero.")
        return

    manifest = load_manifest()
    catalog = load_sku_catalog()
    existing = existing_pending_filenames()
    total = len(manifest)
    remaining = len(existing)
    done = total - remaining
    st.progress(done / total if total else 0)
    st.caption(f"{done:,} revisados de {total:,} ({remaining:,} pendientes)".replace(",", "."))

    status_filter = st.radio(
        "Orden de trabajo",
        ["Todos", "predicted", "low_confidence", "unknown"],
        horizontal=True,
        format_func=lambda s: "Todos (por confianza)" if s == "Todos" else STATUS_LABEL[s],
    )

    st.session_state.setdefault("skipped", set())
    queue = build_queue(manifest, existing, status_filter)
    queue = queue[~queue["filename"].isin(st.session_state.skipped)]

    if st.session_state.skipped:
        with st.expander(f"Saltados en esta sesión ({len(st.session_state.skipped)})"):
            if st.button("Reincluir todos los saltados"):
                st.session_state.skipped = set()
                st.rerun()

    if queue.empty:
        st.success("No quedan crops pendientes con este filtro. 🎉")
        return

    row = queue.iloc[0]
    suggested_id = row["suggested_sku_id"] if pd.notna(row["suggested_sku_id"]) else None
    suggested_score = row["suggested_score"]

    col_img, col_info = st.columns([1, 1])
    with col_img:
        st.image(str(PENDING_DIR / row["filename"]), width="stretch")
        source_image = Path(row["source_image"]) if pd.notna(row["source_image"]) else None
        if source_image and source_image.exists():
            with st.expander("Ver foto completa"):
                st.image(str(source_image), width="stretch")
        elif source_image:
            st.caption("Foto original no disponible en esta máquina.")

    with col_info:
        st.caption(f"{row['image_id']} · box {row['box_id']}")
        st.write(f"**Confianza del detector:** {row['confidence']:.2f}" if pd.notna(row["confidence"]) else "—")
        st.write(f"**Sugerencia:** {STATUS_LABEL.get(row['suggested_status'], row['suggested_status'])}")
        if suggested_id:
            st.write(f"{sku_label(suggested_id, catalog)} · score {suggested_score:.2f}")
        else:
            st.write("Sin sugerencia.")

        if suggested_id and st.button("✓ Confirmar sugerencia", type="primary", width="stretch"):
            apply_decision(row, "confirmed_suggestion", suggested_id)
            st.rerun()

        with st.form("assign_other", clear_on_submit=True):
            options = catalog["sku_id"].dropna().tolist()
            picked = st.selectbox(
                "Elegir otro SKU del catálogo",
                options,
                format_func=lambda sid: sku_label(sid, catalog),
                index=None,
                placeholder="Buscar SKU…",
            )
            new_sku = st.text_input("...o escribir un sku_id nuevo")
            if st.form_submit_button("Asignar", width="stretch"):
                chosen = (new_sku or "").strip() or picked
                if chosen:
                    apply_decision(row, "manual_assign", chosen)
                    st.rerun()
                else:
                    st.warning("Elegí un SKU o escribí uno nuevo.")

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("✗ No es un producto", width="stretch"):
                apply_decision(row, "rejected", "")
                st.rerun()
        with col_b:
            if st.button("Saltar por ahora", width="stretch"):
                st.session_state.skipped.add(row["filename"])
                st.rerun()


if __name__ == "__main__":
    main()
