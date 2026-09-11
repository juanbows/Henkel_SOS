"""Assemble a brand-level classification dataset from Claude's visual crop labels.

Reads data/interim/crops/claude_labels.csv (lote 1) and
claude_labels_batch2.csv (lote 2) -- visual brand labels Claude produced by
looking at crops directly, no human confirmation pass yet (explicitly
skipped per project decision: brand-level accuracy is enough for a first
share-of-shelf pass, exact-SKU accuracy can wait). Only brands with at
least --min-samples labeled crops become a class; everything else is
dropped rather than forced into a class with too little signal.

Output: data/processed/recognition/{train,val}/<brand>/<file>.jpg
Split is group-aware by source image_id (same shelf photo never straddles
train/val), matching build_splits.py's rationale for the detector.
"""

from __future__ import annotations

import argparse
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

LOTE1_LABELS = Path("data/interim/crops/claude_labels.csv")
LOTE1_CROPS_DIR = Path("data/interim/crops/pending")
LOTE2_LABELS = Path("data/interim/crops/claude_labels_batch2.csv")
LOTE2_CROPS_DIR = Path("data/interim/crops/nuevos_crops")

# Topex rescatado de los recortes sin etiquetar. El clasificador propuso los
# candidatos y cada banda de confianza se reviso a ojo antes de aceptarla: por
# encima de 0,85 la precision medida es del 96-100%, por debajo cae al 80%. Eso
# es etiquetado asistido, no self-training -- la diferencia esta en que alguien
# miro las imagenes, que es justo lo que faltaba en las rondas que fracasaron.
#
# Los recortes viven en las dos carpetas, asi que el archivo aparece dos veces y
# la que no corresponde simplemente no encuentra el jpg.
# marcas_mined.csv extiende la misma idea a Henkel, Afix y Sika. Cada clase se
# reviso en hoja de contacto antes de aceptarla: Henkel 50/50, Sika 50/50, Afix
# 49/50. "No identificado" se probo y se descarto -- solo 78% de precision, y una
# etiqueta de ilegible sobre algo que si se lee ensena a abstenerse cuando no
# corresponde, que es el error opuesto al que esa clase existe para evitar.
EXTRA_SOURCES = [
    (Path("data/interim/crops/topex_mined.csv"), LOTE1_CROPS_DIR),
    (Path("data/interim/crops/topex_mined.csv"), LOTE2_CROPS_DIR),
    (Path("data/interim/crops/marcas_mined.csv"), LOTE1_CROPS_DIR),
    (Path("data/interim/crops/marcas_mined.csv"), LOTE2_CROPS_DIR),
]

BRAND_ALIASES = {
    "PegaStic": "Pega Stic",
}

# Producer-level grouping. Project decision: share-of-shelf only needs "whose
# product is this" (Henkel vs the competition), not the exact brand line -- and
# collapsing Afix/Sista/Pattex into Henkel removes the within-Henkel confusions
# that dominated the 7-class confusion matrix.
BRAND_TO_PRODUCER = {
    "Afix": "Henkel", "Sista": "Henkel", "Pattex": "Henkel", "Loctite": "Henkel",
    "Sika": "Sika", "Topex": "Topex", "Soudal": "Soudal", "Pega Stic": "Pega Stic",
}

# The granularity the share-of-shelf report actually needs: Henkel / Afix / Sika,
# with everything else pooled. "Otros" is not padding -- without it every Topex or
# Soudal facing would be forced into one of the three reported buckets and inflate
# it, which is exactly the error this level exists to avoid.
BRAND_TO_REPORT = {
    "Sista": "Henkel", "Pattex": "Henkel", "Loctite": "Henkel",
    "Afix": "Afix",
    "Sika": "Sika",
    # The review team answers in these classes directly (see the review-app), so
    # they must map to themselves. Without these two the .get(brand, "Otros")
    # fallback below would quietly file every human-labeled Henkel as "Otros".
    "Henkel": "Henkel", "Otros": "Otros",
    # Topex sale de "Otros" y pasa a clase propia: tiene 239 recortes etiquetados,
    # comparable a Afix (284), y es el competidor mas presente en estas gondolas
    # despues de Sika. Dentro de "Otros" era la mayoria de esa clase, asi que
    # "Otros" pasa a significar lo que deberia -- marcas sueltas y poco frecuentes.
    "Topex": "Topex",
}

# Same reporting target, but Henkel's sub-brands stay separate during TRAINING.
# "Henkel" is visually heterogeneous (teal Sista tubes, black/yellow Pattex
# cartridges); asking one class to cover both hurts. Each sub-brand is coherent on
# its own, so the model learns them better and REPORT_COLLAPSE folds them into
# Henkel afterwards -- a Sista/Pattex mix-up is then free, both are Henkel anyway.
BRAND_TO_REPORT_SPLIT = {
    "Sista": "Sista", "Pattex": "Pattex", "Loctite": "Pattex",
    "Afix": "Afix",
    "Sika": "Sika",
}
REPORT_COLLAPSE = {"Sista": "Henkel", "Pattex": "Henkel"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-samples", type=int, default=30, help="Minimum labeled crops for a class to be kept.")
    parser.add_argument(
        "--level", choices=["brand", "producer", "report", "report_split"], default="report",
        help="Class granularity. 'producer' (default) groups Afix/Sista/Pattex under Henkel -- "
        "that's the granularity share-of-shelf actually needs, and it drops the within-Henkel "
        "confusions. 'brand' keeps each brand line as its own class.",
    )
    parser.add_argument(
        "--illegible-class", type=str, default="No identificado",
        help="Class name for products whose brand no human could read. Pass an empty string to "
        "drop them, which is what every round before this one did -- see load_labeled_rows.",
    )
    parser.add_argument(
        "--clean", action=argparse.BooleanOptionalAction, default=True,
        help="Wipe --output before writing. Required for correctness, not tidiness: the "
        "group split depends on the row set, so a rebuild that adds or removes rows "
        "reshuffles which crops land in val, and files left from the previous run stay "
        "in train. That puts the same crop in both splits and inflates val accuracy.",
    )
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("data/processed/recognition"))
    parser.add_argument("--report", type=Path, default=Path("runs/reports/build_brand_dataset_summary.csv"))
    return parser.parse_args()


def normalize_brand(brand_text) -> str | None:
    if not brand_text or pd.isna(brand_text):
        return None
    brand = brand_text.replace(" (probable)", "").strip()
    if "," in brand:
        return None  # ambiguous multi-brand label, drop rather than guess
    return BRAND_ALIASES.get(brand, brand)


def load_labeled_rows(labels_path: Path, crops_dir: Path, level: str = "brand",
                      illegible_class: str | None = None) -> list[dict]:
    rows = []
    for row in pd.read_csv(labels_path, dtype=str).to_dict("records"):
        if row.get("is_product") != "True":
            continue
        brand = normalize_brand(row.get("brand_text", ""))
        if brand is None:
            # A product whose brand nobody could read. Dropping these trains a
            # classifier that has no way to say "I can't tell" -- but at inference
            # it still labels every facing, so a third of the shelf gets credited
            # to whichever brand the crop happens to resemble. Measured: those
            # crops land 38.6% on Afix (14.5% of reality) and 13.2% on Henkel
            # (33.6% of reality), which inflates a competitor and deflates the
            # client in the share report. Learning them as their own class is what
            # lets the report say "no identificado" instead of guessing.
            if illegible_class is None or not pd.isna(row.get("brand_text", "")):
                continue
            rows.append({"brand": illegible_class, "image_id": row["image_id"],
                         "crop_path": crops_dir / row["filename"]})
            if not rows[-1]["crop_path"].exists():
                rows.pop()
            continue
        if level == "producer":
            brand = BRAND_TO_PRODUCER.get(brand, brand)
        elif level == "report":
            brand = BRAND_TO_REPORT.get(brand, "Otros")
        elif level == "report_split":
            brand = BRAND_TO_REPORT_SPLIT.get(brand, "Otros")
        crop_path = crops_dir / row["filename"]
        if not crop_path.exists():
            continue
        rows.append({"brand": brand, "image_id": row["image_id"], "crop_path": crop_path})
    return rows


def group_split(rows: list[dict], val_size: float, seed: int) -> tuple[list[dict], list[dict]]:
    from sklearn.model_selection import GroupShuffleSplit

    groups = [r["image_id"] for r in rows]
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    train_idx, val_idx = next(splitter.split(rows, groups=groups))
    return [rows[i] for i in train_idx], [rows[i] for i in val_idx]


def main() -> None:
    args = parse_args()

    illegible = args.illegible_class or None
    all_rows = (
        load_labeled_rows(LOTE1_LABELS, LOTE1_CROPS_DIR, args.level, illegible)
        + load_labeled_rows(LOTE2_LABELS, LOTE2_CROPS_DIR, args.level, illegible)
    )
    for labels_path, crops_dir in EXTRA_SOURCES:
        if labels_path.exists():
            all_rows += load_labeled_rows(labels_path, crops_dir, args.level, illegible)
    counts = Counter(r["brand"] for r in all_rows)
    kept_brands = {b for b, n in counts.items() if n >= args.min_samples}
    dropped_brands = {b: n for b, n in counts.items() if n < args.min_samples}

    kept_rows = [r for r in all_rows if r["brand"] in kept_brands]

    if args.clean and args.output.exists():
        shutil.rmtree(args.output)
        # .gitkeep is tracked and is what keeps the (otherwise gitignored) output
        # directory present in a fresh clone; wiping it makes the next clone miss it.
        args.output.mkdir(parents=True)
        (args.output / ".gitkeep").touch()
    for split in ("train", "val"):
        for brand in kept_brands:
            (args.output / split / brand).mkdir(parents=True, exist_ok=True)

    train_rows, val_rows = group_split(kept_rows, args.val_size, args.seed)

    report_rows = []
    for split_name, split_rows in (("train", train_rows), ("val", val_rows)):
        for r in split_rows:
            dest = args.output / split_name / r["brand"] / r["crop_path"].name
            shutil.copy2(r["crop_path"], dest)
            report_rows.append({"split": split_name, "brand": r["brand"], "image_id": r["image_id"], "file": r["crop_path"].name})

    args.report.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(report_rows).to_csv(args.report, index=False)

    print(f"Clases incluidas (>= {args.min_samples} muestras):")
    for b in sorted(kept_brands, key=lambda x: -counts[x]):
        n_train = sum(1 for r in train_rows if r["brand"] == b)
        n_val = sum(1 for r in val_rows if r["brand"] == b)
        print(f"  {b}: {counts[b]} total -> {n_train} train / {n_val} val")
    if dropped_brands:
        print(f"\nDescartadas por pocas muestras (< {args.min_samples}): {dropped_brands}")
    print(f"\nDataset -> {args.output}")
    print(f"Reporte -> {args.report}")


if __name__ == "__main__":
    main()
