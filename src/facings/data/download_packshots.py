"""Download clean per-SKU studio product photos ("packshots") from a CDN.

Reads data/raw/metadata/urls-imagenes-skus.csv (codigo, grupo, sufijo,
url_imagen, url_ficha -- already-resolved URLs, no Excel/openpyxl needed)
and saves into data/raw/packshots/<codigo>/, the exact layout
build_gallery.py already expects.

These are STUDIO photos (single product, clean background) -- good
reference material for the SKU/brand recognition gallery (build_gallery.py
-> FAISS embeddings), but NOT a substitute for real gondola photos when
training the "producto" detector: the visual distribution is completely
different (no shelf clutter, no camera angle, no occlusion), so mixing
these into detection training data would hurt more than help unless run
through gondola-simulating augmentation first (not built).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import requests

DEFAULT_URLS_CSV = Path("data/raw/metadata/urls-imagenes-skus.csv")
DEFAULT_OUTPUT = Path("data/raw/packshots")
DEFAULT_REPORT = Path("runs/reports/download_packshots_summary.csv")
MIN_BYTES = 6000  # below this is usually a gray CDN placeholder
PAUSE_SECONDS = 0.3

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/125.0 Safari/537.36",
    "Referer": "https://www.homecenter.com.co/",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urls-csv", type=Path, default=DEFAULT_URLS_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--pause", type=float, default=PAUSE_SECONDS)
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N SKU codes (testing).")
    return parser.parse_args()


def load_rows(urls_csv: Path) -> list[dict]:
    with urls_csv.open("r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def fetch(session: requests.Session, url: str) -> bytes | None:
    try:
        response = session.get(url, timeout=25)
    except requests.RequestException:
        return None
    if response.status_code == 200 and len(response.content) >= MIN_BYTES:
        return response.content
    return None


def main() -> None:
    import time

    args = parse_args()
    rows = load_rows(args.urls_csv)

    codes = sorted({r["codigo"] for r in rows})
    if args.limit:
        codes = codes[: args.limit]

    session = requests.Session()
    session.headers.update(HEADERS)

    report_rows = []
    codes_with_image = 0
    for i, codigo in enumerate(codes, 1):
        code_rows = [r for r in rows if r["codigo"] == codigo]
        grupo = code_rows[0]["grupo"]
        dest_dir = args.output / codigo
        downloaded = 0

        for row in code_rows:
            content = fetch(session, row["url_imagen"])
            if content is None:
                continue
            dest_dir.mkdir(parents=True, exist_ok=True)
            suffix = row["sufijo"] or "_00"
            if suffix == "principal":
                suffix = "_00"
            dest_path = dest_dir / f"{codigo}{suffix}.webp"
            dest_path.write_bytes(content)
            report_rows.append({
                "codigo": codigo, "grupo": grupo, "sufijo": row["sufijo"],
                "archivo": str(dest_path), "bytes": len(content),
            })
            downloaded += 1
            time.sleep(args.pause)

        status = f"{downloaded} img" if downloaded else "SIN IMAGEN"
        print(f"[{i:3}/{len(codes)}] {codigo:<9} {grupo:<12} {status}")
        if downloaded:
            codes_with_image += 1

    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["codigo", "grupo", "sufijo", "archivo", "bytes"])
        writer.writeheader()
        writer.writerows(report_rows)

    print(f"\n{len(report_rows)} imagen(es) descargadas -> {args.output}")
    print(f"{codes_with_image}/{len(codes)} codigos con al menos 1 imagen")
    print(f"Reporte -> {args.report}")


if __name__ == "__main__":
    main()
