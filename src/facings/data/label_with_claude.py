"""Label detector boxes with Claude, through the Claude Code subscription, in small batches.

Labelling by opening contact sheets inside an interactive session worked for a few
thousand crops and then took the editor down: every image stays in that conversation,
which reached 83 MB. Here each sheet goes to its own short `claude -p` process, with no
history and no saved session, and the answer lands on disk. The session that launched
this never sees an image.

Built around being interrupted and around a usage allowance that runs out:
- Sheets go one at a time, and at most --max-sheets per run.
- Every answer is appended right away, keyed by box, so a rerun only sends what has no
  answer yet.
- Hitting the plan's usage limit stops the run cleanly: run it again later.

Run --validate first: it labels boxes that already have a blind label and reports the
agreement, which is what decides whether these labels are good enough to train on.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

CLASSES = ["Afix", "Henkel", "Sika", "Topex", "Otros", "No identificado", "No producto"]
COLUMNS, ROWS = 4, 3
CELL_W, CELL_H = 300, 400
DEFAULT_PHOTOS = Path("data/interim/normalized_photos")
CLI_TIMEOUT_SECONDS = 300
LIMIT_MARKERS = ("usage limit", "rate limit", "limit reached", "hit your", "quota")

SYSTEM_PROMPT = """Etiquetas recortes de fotos de góndolas de adhesivos y selladores en ferreterías de Colombia. Cada recorte es una caja que propuso un detector. Recibes una hoja con recortes numerados.

Para cada número, responde una clase:
- Afix: etiqueta morada con el logo "Afix" (Pegadit, PU Flex, Constru Max, MR-60, PL 285).
- Henkel: Sista (verde azulado, FT 101, Baños y Cocinas, Duroplus, F107), Pattex (negro y amarillo, No Más Clavos, Uno Para Todo) o Loctite.
- Sika: naranja o amarillo con el triángulo rojo de Sika (Sikaflex, SikaSeal, Sika Boom, Silicona Multiuso).
- Topex: logo "topex" sobre blanco con negro y rojo, en cartuchos, frascos, galones o blíster.
- Otros: un producto cuya marca se lee y no es ninguna de las anteriores (Soudal, Corona, Pega Stic, Super Cryl, tesa, Fester, Durepoxi, Yumbolón).
- No identificado: un envase real cuya marca no se puede determinar: borroso, de espaldas, muy tapado.
- No producto: lo que no es un envase a la venta: cartel, precio, cenefa, estante, cartón, bolsa, tapones borrosos de la fila de atrás, un trozo que no deja ver el envase. También una bandeja con su letrero.

Criterios: el color y la forma cuentan si son inconfundibles, aunque no se lea el texto. Una caja con más de un envase de la misma marca lleva esa marca. Un producto impreso en un cartel es "No producto". Si dudas entre una marca y "No identificado", marca certeza baja. Responde todos los números de la hoja, una vez cada uno."""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "labels": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer"},
                    "label": {"type": "string", "enum": CLASSES},
                    "certeza": {"type": "string", "enum": ["alta", "baja"]},
                },
                "required": ["n", "label", "certeza"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["labels"],
    "additionalProperties": False,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boxes", type=Path, required=True, help="CSV with image_id,x1,y1,x2,y2 (normalized).")
    parser.add_argument("--output", type=Path, required=True, help="Labels CSV; appended to, never overwritten.")
    parser.add_argument("--photos", type=Path, default=DEFAULT_PHOTOS)
    parser.add_argument("--max-sheets", type=int, default=25, help="Sheets per run. Each one holds 12 crops.")
    parser.add_argument("--pause-seconds", type=float, default=2.0, help="Between sheets, to go easy on the plan.")
    parser.add_argument("--effort", type=str, default="low")
    parser.add_argument("--claude-bin", type=str, default=None)
    parser.add_argument("--validate", action="store_true", help="Boxes have a `label` column: report agreement with it.")
    return parser.parse_args()


def find_claude(explicit: str | None) -> str:
    """The CLI lives inside the VS Code extension here, and its folder changes on update."""
    if explicit:
        return explicit
    on_path = shutil.which("claude")
    if on_path:
        return on_path
    bundled = sorted(Path.home().glob(".vscode-server/extensions/anthropic.claude-code-*/resources/native-binary/claude"),
                     key=lambda p: p.stat().st_mtime)
    if not bundled:
        raise SystemExit("No encuentro el binario de Claude Code. Pásalo con --claude-bin.")
    return str(bundled[-1])


def box_key(row) -> str:
    return f"{row.image_id}_{row.x1:.5f}_{row.y1:.5f}_{row.x2:.5f}_{row.y2:.5f}"


def fit(crop: Image.Image) -> Image.Image:
    scale = min((CELL_W - 6) / crop.width, (CELL_H - 6) / crop.height)
    return crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.Resampling.LANCZOS)


def write_sheet(chunk: pd.DataFrame, photos: Path, path: Path) -> None:
    crops = {}
    for image_id, group in chunk.groupby("image_id"):
        with Image.open(photos / f"{image_id}.jpg") as opened:
            photo = opened.convert("RGB")
        for row in group.itertuples():
            x1, y1 = int(row.x1 * photo.width), int(row.y1 * photo.height)
            x2, y2 = max(x1 + 1, int(row.x2 * photo.width)), max(y1 + 1, int(row.y2 * photo.height))
            crops[row.Index] = photo.crop((x1, y1, x2, y2))

    rows = (len(chunk) + COLUMNS - 1) // COLUMNS
    canvas = Image.new("RGB", (COLUMNS * CELL_W, rows * CELL_H), (28, 28, 28))
    draw = ImageDraw.Draw(canvas)
    for position, index in enumerate(chunk.index):
        x, y = (position % COLUMNS) * CELL_W, (position // COLUMNS) * CELL_H
        canvas.paste(fit(crops[index]), (x + 3, y + 3))
        draw.rectangle((x + 3, y + 3, x + 33, y + 19), fill=(0, 0, 0))
        draw.text((x + 6, y + 5), str(position), fill=(255, 255, 0))
    canvas.save(path, quality=85)


def ask_claude(binary: str, sheet: Path, count: int, effort: str) -> dict:
    """One sheet, one short-lived process. Returns the parsed CLI result envelope."""
    # Inherited session variables would tie the child to the session that launched this.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE_CODE_", "CLAUDE_PID", "CLAUDE_AGENT", "CLAUDE_EFFORT"))}
    prompt = f"Lee la imagen {sheet.name} con Read. Tiene {count} recortes, numerados de 0 a {count - 1}. Clasifica cada uno."
    completed = subprocess.run(
        [binary, "-p", prompt, "--output-format", "json", "--json-schema", json.dumps(OUTPUT_SCHEMA),
         "--system-prompt", SYSTEM_PROMPT, "--tools", "Read", "--allowedTools", "Read", "--effort", effort,
         "--no-session-persistence", "--strict-mcp-config", "--setting-sources", "", "--disable-slash-commands"],
        cwd=sheet.parent, env=env, capture_output=True, text=True, timeout=CLI_TIMEOUT_SECONDS,
    )
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError:
        return {"is_error": True, "result": (completed.stdout + completed.stderr)[:500]}


def labels_from(envelope: dict) -> dict[int, dict] | None:
    payload = envelope.get("structured_output")
    if payload is None:
        try:
            payload = json.loads(envelope.get("result", ""))
        except (json.JSONDecodeError, TypeError):
            return None
    try:
        return {item["n"]: item for item in payload["labels"]}
    except (KeyError, TypeError):
        return None


def report_agreement(output: Path, boxes: pd.DataFrame) -> None:
    answers = pd.read_csv(output)
    merged = answers.merge(boxes[["key", "label"]].rename(columns={"label": "reference"}), on="key")
    print(f"\nAcuerdo con la referencia ({len(merged)} cajas): {100 * (merged['label'] == merged['reference']).mean():.1f}%")
    sure = merged[merged["certeza"] == "alta"]
    print(f"Solo certeza alta ({len(sure)} cajas): {100 * (sure['label'] == sure['reference']).mean():.1f}%")
    print(pd.crosstab(merged["reference"], merged["label"]).to_string())


def main() -> None:
    args = parse_args()
    binary = find_claude(args.claude_bin)
    boxes = pd.read_csv(args.boxes).reset_index(drop=True)
    boxes["key"] = [box_key(row) for row in boxes.itertuples()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(args.output)["key"]) if args.output.exists() else set()
    pending = boxes[~boxes["key"].isin(done)]
    print(f"{len(boxes)} cajas, {len(done)} ya etiquetadas, {len(pending)} pendientes", flush=True)

    per_sheet = COLUMNS * ROWS
    columns = ["image_id", "x1", "y1", "x2", "y2", "key"] + [c for c in ("conf", "reason") if c in pending.columns]
    tokens_in = tokens_out = sheets = failures = 0
    with tempfile.TemporaryDirectory(prefix="label_sheet_") as folder:
        sheet = Path(folder) / "hoja.jpg"
        for start in range(0, len(pending), per_sheet):
            if sheets >= args.max_sheets:
                print(f"Tanda completa ({sheets} hojas). Vuelve a correrlo para seguir.")
                break
            chunk = pending.iloc[start:start + per_sheet]
            write_sheet(chunk, args.photos, sheet)
            try:
                envelope = ask_claude(binary, sheet, len(chunk), args.effort)
            except subprocess.TimeoutExpired:
                failures += 1
                print(f"Hoja {start // per_sheet}: tiempo agotado, se reintentará en otra corrida", flush=True)
                continue

            text = str(envelope.get("result", "")).lower()
            if envelope.get("is_error") and any(marker in text for marker in LIMIT_MARKERS):
                print(f"Límite de uso alcanzado tras {sheets} hojas: {text[:160]}\nLo avanzado quedó guardado.")
                break
            answers = None if envelope.get("is_error") else labels_from(envelope)
            if answers is None:
                failures += 1
                print(f"Hoja {start // per_sheet}: sin respuesta válida: {text[:160]}", flush=True)
                continue

            usage = envelope.get("usage") or {}
            tokens_in += usage.get("input_tokens", 0) + usage.get("cache_read_input_tokens", 0) + usage.get("cache_creation_input_tokens", 0)
            tokens_out += usage.get("output_tokens", 0)
            rows = [{**box, "label": answers[position]["label"], "certeza": answers[position]["certeza"], "source": "claude_subscription"}
                    for position, box in enumerate(chunk[columns].to_dict("records")) if position in answers]
            pd.DataFrame(rows).to_csv(args.output, mode="a", index=False, header=not args.output.exists())
            sheets += 1
            print(f"Hoja {sheets}/{args.max_sheets}: {len(rows)}/{len(chunk)} etiquetas", flush=True)
            time.sleep(args.pause_seconds)

    print(f"\n{sheets} hojas, {failures} fallidas, ~{tokens_in} tokens de entrada, ~{tokens_out} de salida")
    if args.validate and args.output.exists():
        report_agreement(args.output, boxes)


if __name__ == "__main__":
    main()
