"""Almacenamiento local de las capturas de la aplicación.

Cada captura queda en su propia carpeta bajo `CAPTURES_DIR` (por defecto
`data/capturas/`, fuera de git; se cambia con la variable `SOS_CAPTURES_DIR`):

    data/capturas/<session_code>/
        original.<ext>   la fotografía tal como se subió
        procesada.jpg    la fotografía con un recuadro por producto, coloreado por marca
        resultado.json   tienda, fecha, conteo, share por marca, detecciones y metadatos del modelo

Reemplaza al guardado en Supabase (tablas capture_sessions/photos/inference_runs y
el bucket gondola-photos) que la API usaba hasta 2026-12-10.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
import uuid
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CAPTURES_DIR = Path(os.environ.get("SOS_CAPTURES_DIR", "data/capturas"))
DEFAULT_EXHIBITION_TYPE = "gondola_regular"
DEFAULT_CATEGORY = "adhesivos_selladores"

PROCESSED_NAME = "procesada.jpg"
RESULT_NAME = "resultado.json"
PROCESSED_MAX_WIDTH = 2000

# Los mismos colores que scripts/render_demo.py.
BRAND_COLORS = {
    "Henkel": (225, 0, 15),
    "Afix": (140, 60, 190),
    "Sika": (255, 170, 0),
    "Topex": (40, 170, 110),
    "Otros": (130, 130, 130),
    "No identificado": (90, 200, 235),
}
FONTS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]


def slugify(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return text or "tienda"


def _font(size: int):
    for path in FONTS:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def annotate(image: Image.Image, detections: list[dict], brand_share: dict) -> Image.Image:
    """La fotografía con un recuadro por producto y una franja inferior con el share."""
    image = image.convert("RGB")
    scale = min(1.0, PROCESSED_MAX_WIDTH / image.width)
    canvas = image.resize((int(image.width * scale), int(image.height * scale)), Image.LANCZOS)
    width, height = canvas.size
    draw = ImageDraw.Draw(canvas)

    stroke = max(2, round(width / 700))
    for det in detections:
        cx, cy, w, h = det["bbox_normalized_cxcywh"]
        box = [(cx - w / 2) * width, (cy - h / 2) * height,
               (cx + w / 2) * width, (cy + h / 2) * height]
        draw.rectangle(box, outline=BRAND_COLORS.get(det.get("brand"), (150, 150, 150)), width=stroke)

    size = max(14, round(width / 70))
    font = _font(size)
    rows = [f"{len(detections)} productos detectados"] + [
        f"{brand} {entry['share_pct']}% ({entry['count']})"
        for brand, entry in (brand_share.get("by_brand") or {}).items()
    ]
    line = int(size * 1.5)
    sheet = Image.new("RGB", (width, height + line * len(rows) + size), (17, 16, 20))
    sheet.paste(canvas, (0, 0))
    draw = ImageDraw.Draw(sheet)
    y = height + size // 2
    for i, text in enumerate(rows):
        x = size
        if i > 0:
            brand = text.rsplit(" ", 2)[0]
            draw.rectangle([x, y + 3, x + size, y + 3 + size],
                           fill=BRAND_COLORS.get(brand, (150, 150, 150)))
            x += int(size * 1.6)
        draw.text((x, y), text, font=font, fill=(240, 240, 240))
        y += line
    return sheet


def save_capture(
    *,
    store_name: str,
    photo_bytes: bytes,
    photo_filename: str,
    image: Image.Image,
    inference: dict,
    brand_share: dict,
    exhibition_type: str = DEFAULT_EXHIBITION_TYPE,
    category: str = DEFAULT_CATEGORY,
) -> dict:
    """Guarda la captura en disco y devuelve sus identificadores."""
    now = datetime.now(UTC)
    session_code = f"{slugify(store_name)}_{now.astimezone().strftime('%Y%m%d_%H%M%S')}"
    folder = CAPTURES_DIR / session_code
    suffix = 1
    while folder.exists():
        suffix += 1
        folder = CAPTURES_DIR / f"{session_code}_{suffix}"
    session_code = folder.name
    folder.mkdir(parents=True)

    extension = Path(photo_filename).suffix.lower() or ".jpg"
    original_name = f"original{extension}"
    (folder / original_name).write_bytes(photo_bytes)
    annotate(image, inference["detections"], brand_share).save(folder / PROCESSED_NAME, quality=90)

    capture = {
        "session_id": str(uuid.uuid4()),
        "session_code": session_code,
        "photo_id": session_code,
        "store_id": slugify(store_name),
        "store_name": store_name,
        "captured_at": now.isoformat(),
    }
    result = {
        **capture,
        "exhibition_type": exhibition_type,
        "category": category,
        "original_filename": photo_filename,
        "files": {"original": original_name, "processed": PROCESSED_NAME},
        "run_metadata": inference["run_metadata"],
        "image": inference["image"],
        "results": inference["results"],
        "brand_share": brand_share,
        "detections": inference["detections"],
    }
    (folder / RESULT_NAME).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return capture


def list_captures(limit: int = 20) -> list[dict]:
    """Las capturas guardadas, de la más reciente a la más antigua."""
    if not CAPTURES_DIR.exists():
        return []
    results = []
    for path in CAPTURES_DIR.glob(f"*/{RESULT_NAME}"):
        try:
            results.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    results.sort(key=lambda r: r.get("captured_at", ""), reverse=True)
    return results[:limit]
