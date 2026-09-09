"""Pull the team's crop reviews out of Supabase into the training pipeline.

Two jobs, in this order, because the second depends on trusting the first.

**Agreement.** Every 20th crop in the queue goes to all five reviewers. This
compares their answers on those, per reviewer and per pair. A reviewer who
agrees with everyone else 60% of the time is not adding labels, they are adding
noise, and their rows must be dropped before training rather than after -- the
whole point of the false-positive cleaning is that a wrong label is worse than
no label. Median decision time is reported alongside: a run of sub-second
answers usually explains a low agreement score.

**Ingestion.** Writes data/interim/crops/human_reviews.csv in the same schema as
claude_labels.csv, so locate_reviewed_crops.py picks it up with no special
casing and everything downstream -- clean_pseudo_labels, build_brand_dataset,
evaluate_against_review -- inherits the new labels for free.

Control crops get a majority verdict; a tie is dropped rather than broken
arbitrarily. 'no_se_lee' is written as an empty brand, not as 'Otros': it means
the reviewer could not read the label, which trains nothing, while 'Otros' is
the positive claim that a legible brand is not one of the three we report.
"""

from __future__ import annotations

import argparse
import os
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import pandas as pd

CROP_DIRS = {"lote1": "data/interim/crops/pending", "lote2": "data/interim/crops/nuevos_crops"}
DEFAULT_OUTPUT = Path("data/interim/crops/human_reviews.csv")
DEFAULT_REPORT = Path("runs/reports/crop_review_agreement.md")
MIN_AGREEMENT = 0.75


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--min-agreement", type=float, default=MIN_AGREEMENT,
                        help="Reviewers below this on the control slice are excluded from the output.")
    parser.add_argument("--keep-all", action="store_true", help="Ingest every reviewer regardless of agreement.")
    return parser.parse_args()


def fetch_rows() -> pd.DataFrame:
    from dotenv import load_dotenv
    from supabase import create_client

    load_dotenv(Path(__file__).resolve().parents[3] / ".env")
    client = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_ROLE_KEY"])

    rows, page, size = [], 0, 1000
    while True:
        batch = client.table("crop_reviews_v2").select("*").range(page * size, (page + 1) * size - 1).execute()
        rows.extend(batch.data)
        if len(batch.data) < size:
            break
        page += 1
    return pd.DataFrame(rows)


def verdict(row: dict) -> str:
    """One comparable string per answer, so is_product and brand agree together."""
    return "no_producto" if not row["is_product"] else str(row["brand"])


def agreement_report(df: pd.DataFrame, min_agreement: float) -> tuple[dict[str, float | None], list[str]]:
    control = df[df["is_control"].astype(bool)]
    lines = ["# Acuerdo entre revisores", ""]
    if control.empty:
        lines.append("Todavía no hay crops de control revisados.")
        return {}, lines

    by_crop: dict[str, dict[str, str]] = defaultdict(dict)
    for row in control.to_dict("records"):
        by_crop[row["crop_id"]][row["reviewer_id"]] = verdict(row)

    reviewers = sorted(control["reviewer_id"].unique())
    lines.append(f"{len(by_crop)} crops de control, {len(reviewers)} revisores.")
    lines.append("")

    # Per reviewer: how often they match the majority of the others on the same crop.
    # A reviewer with no overlapping crops scores None, not 0 -- unmeasured and bad
    # are different things, and conflating them silently throws away the work of
    # whoever happens to be first to finish the control slice.
    scores: dict[str, float | None] = {}
    lines += ["## Coincidencia con la mayoría", "", "| Revisor | Crops | Coincide | Mediana seg/crop |", "|---|---|---|---|"]
    for reviewer in reviewers:
        hits = seen = 0
        for answers in by_crop.values():
            if reviewer not in answers or len(answers) < 2:
                continue
            others = [v for r, v in answers.items() if r != reviewer]
            majority, _ = Counter(others).most_common(1)[0]
            seen += 1
            hits += answers[reviewer] == majority
        scores[reviewer] = hits / seen if seen else None
        secs = df.loc[df["reviewer_id"] == reviewer, "decision_ms"].dropna().median()
        secs_txt = f"{secs / 1000:.1f}" if pd.notna(secs) else "—"
        if scores[reviewer] is None:
            pct_txt = "sin solapamiento"
        else:
            flag = "" if scores[reviewer] >= min_agreement else "  ⚠️"
            pct_txt = f"{100 * scores[reviewer]:.0f}%{flag}"
        lines.append(f"| {reviewer} | {seen} | {pct_txt} | {secs_txt} |")

    lines += ["", "## Acuerdo por pares", "", "| Par | Crops en común | Acuerdo |", "|---|---|---|"]
    for a, b in combinations(reviewers, 2):
        both = [(ans[a], ans[b]) for ans in by_crop.values() if a in ans and b in ans]
        if not both:
            continue
        pct = 100 * sum(x == y for x, y in both) / len(both)
        lines.append(f"| {a} ↔ {b} | {len(both)} | {pct:.0f}% |")

    return scores, lines


def resolve(df: pd.DataFrame) -> list[dict]:
    """One final verdict per crop: majority on control crops, the lone answer elsewhere."""
    out = []
    for crop_id, group in df.groupby("crop_id"):
        answers = [verdict(r) for r in group.to_dict("records")]
        counts = Counter(answers).most_common()
        if len(counts) > 1 and counts[0][1] == counts[1][1]:
            continue  # genuine tie: no verdict is better than a coin flip
        final = counts[0][0]

        lote, _, stem = str(crop_id).partition("_")
        if lote not in CROP_DIRS:
            continue
        image_id = stem.split("__")[0]
        box_id = stem.split("__box")[-1]
        out.append({
            "image_id": image_id,
            "box_id": box_id,
            "filename": f"{stem}.jpg",
            "is_product": final != "no_producto",
            # 'no_se_lee' -> blank: an abstention, not the 'Otros' class.
            "brand_text": "" if final in ("no_producto", "no_se_lee") else final,
        })
    return out


def main() -> None:
    args = parse_args()
    df = fetch_rows()
    if df.empty:
        print("crop_reviews_v2 está vacía todavía.")
        return
    print(f"{len(df)} revisiones de {df['reviewer_id'].nunique()} personas sobre {df['crop_id'].nunique()} crops")

    scores, lines = agreement_report(df, args.min_agreement)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Reporte de acuerdo -> {args.report}")

    dropped = [r for r, s in scores.items() if s is not None and s < args.min_agreement]
    if dropped and not args.keep_all:
        print(f"Excluidos por bajo acuerdo (<{args.min_agreement:.0%}): {', '.join(dropped)}")
        df = df[~df["reviewer_id"].isin(dropped)]

    rows = resolve(df)
    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    n_fp = int((~out["is_product"]).sum()) if not out.empty else 0
    print(f"{len(out)} veredictos ({n_fp} negativos nuevos) -> {args.output}")
    print("Siguiente: python -m facings.data.locate_reviewed_crops   (recalcula las cajas)")


if __name__ == "__main__":
    main()
