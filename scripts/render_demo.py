"""Dibuja la salida de la API sobre una fotografía, en calidad de presentación.

Pide el análisis a la aplicación en lugar de correr su propia inferencia. Esa es
la diferencia que importa: lo que se ve en la diapositiva sale del mismo camino
que el público ve en vivo, así que no pueden diferir. Una copia local de la
inferencia se desincroniza en cuanto cambia un umbral en la API.

Uso, con la API levantada (guarda la captura en Supabase, como la app):
    python -m uvicorn facings.app.api:app --host 0.0.0.0 --port 8000
    python scripts/render_demo.py --photo runs/reports/GONDOLA_CALLE80.jpg

Sin servidor y sin tocar Supabase: --local corre la misma API dentro de este proceso
y solo se salta el guardado de la captura. Acepta varias fotos:
    python scripts/render_demo.py --local --photo a.jpg b.jpg --output a_res.jpg b_res.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFont

# Topex tiene color propio desde que dejó de caer en "Otros": era la mayoría de
# esa clase, así que sin separarlo el reporte escondía al competidor más presente
# en estas góndolas detrás de una etiqueta genérica.
COLORS = {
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
]


def font(size: int):
    for path in FONTS:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--photo", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, nargs="+", default=[Path("runs/reports/demo.jpg")])
    p.add_argument("--local", action="store_true",
                   help="API en este proceso, sin servidor y sin guardar la captura en Supabase.")
    p.add_argument("--api", type=str, default="http://localhost:8000")
    p.add_argument("--store", type=str, default="Demo")
    p.add_argument("--max-width", type=int, default=2000)
    return p.parse_args()


def local_client():
    """The app's own FastAPI object, with the capture's Supabase write stubbed out."""
    from fastapi.testclient import TestClient

    from facings.app import api

    api.get_supabase_client = lambda **kwargs: None
    api.persist_capture = lambda client, **kwargs: {
        "session_id": "-", "session_code": "-", "photo_id": "-", "store_id": "-",
        "store_name": kwargs.get("store_name", "-"), "captured_at": "-"}
    return TestClient(api.app)


def analyze(photo: Path, args: argparse.Namespace, client=None) -> dict:
    files = {"photo": (photo.name, photo.read_bytes(), "image/jpeg")}
    if client is not None:
        data = client.post("/api/captures", files=files, data={"store_name": args.store}).json()
    else:
        data = requests.post(f"{args.api}/api/captures", files=files, data={"store_name": args.store}, timeout=180).json()
    if "detail" in data:
        raise SystemExit(f"La API respondió: {data['detail'][:200]}")
    return data


def main() -> None:
    args = parse_args()
    if len(args.output) != len(args.photo):
        raise SystemExit("--output necesita una ruta por cada --photo")
    if args.local:
        with local_client() as client:
            for photo, output in zip(args.photo, args.output):
                draw(analyze(photo, args, client), photo, output, args.max_width)
    else:
        for photo, output in zip(args.photo, args.output):
            draw(analyze(photo, args), photo, output, args.max_width)


def draw(data: dict, photo: Path, output: Path, max_width: int) -> None:

    dets = data["detections"]
    share = data["brand_share"]["by_brand"]
    print(f"{data['results']['total_products_detected']} caras (respuesta de la API)")

    image = Image.open(photo).convert("RGB")
    scale = min(1.0, max_width / image.width)
    canvas = image.resize((int(image.width * scale), int(image.height * scale)), Image.LANCZOS)
    W, H = canvas.size
    draw = ImageDraw.Draw(canvas, "RGBA")

    stroke = max(2, round(W / 700))
    for det in dets:
        cx, cy, w, h = det["bbox_normalized_cxcywh"]
        x1, y1 = (cx - w / 2) * W, (cy - h / 2) * H
        x2, y2 = (cx + w / 2) * W, (cy + h / 2) * H
        color = COLORS.get(det["brand"], (150, 150, 150))
        draw.rectangle([x1, y1, x2, y2], outline=color + (255,), width=stroke)
        # Filo blanco interior, solo si la caja da: una cara muy angosta dejaría
        # el rectángulo interior invertido y PIL lo rechaza.
        if x2 - x1 > 2.5 * stroke and y2 - y1 > 2.5 * stroke:
            draw.rectangle([x1 + stroke, y1 + stroke, x2 - stroke, y2 - stroke],
                           outline=(255, 255, 255, 90), width=1)

    # Franja inferior con la leyenda: cualquier panel encima tapa mercadería, y en
    # una imagen cuyo argumento es cuántas caras encuentra, tapar producto es lo
    # que no conviene. La tipografía se achica hasta que las clases entran enteras.
    rows = list(share.items())
    title = f"{len(dets)} caras detectadas"
    fs = max(15, round(W / 62))
    pad = round(fs * 0.9)

    def medir(size: int):
        f_big, f_small = font(int(size * 1.5)), font(size)
        items = sum(size + int(size * 0.7)
                    + draw.textlength(f"{b} {e['share_pct']}%", font=f_small)
                    + size * 1.4 for b, e in rows)
        return draw.textlength(title, font=f_big) + size * 2.2 + items, f_big, f_small

    while fs > 10:
        total, f_big, f_small = medir(fs)
        if pad * 2 + total <= W:
            break
        fs -= 1

    bar = int(fs * 3.4)
    sheet = Image.new("RGB", (W, H + bar), (17, 16, 20))
    sheet.paste(canvas, (0, 0))
    canvas = sheet
    draw = ImageDraw.Draw(canvas, "RGBA")

    y = H + (bar - int(fs * 1.5)) // 2
    draw.text((pad, y - int(fs * 0.1)), title, font=f_big, fill=(255, 255, 255))
    x = pad + draw.textlength(title, font=f_big) + fs * 2.2
    ty = y + int(fs * 0.28)
    for brand, entry in rows:
        color = COLORS.get(brand, (150, 150, 150))
        draw.rectangle([x, ty + 3, x + fs, ty + 3 + fs], fill=color + (255,))
        text = f"{brand} {entry['share_pct']}%"
        draw.text((x + fs + int(fs * 0.7), ty), text, font=f_small, fill=(240, 240, 240))
        x += fs + int(fs * 0.7) + draw.textlength(text, font=f_small) + fs * 1.4

    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, quality=93)
    print(f"-> {output}")
    for brand, entry in rows:
        print(f"  {brand:18s} {entry['share_pct']:5.1f}%  ({entry['count']})")


if __name__ == "__main__":
    main()
