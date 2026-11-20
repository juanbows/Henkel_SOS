"""Have Claude look at rendered results, in a separate `claude -p` process per image.

Two jobs, both through the Claude Code subscription, so no image ever enters an
interactive session (docs/ronda8.md, section 3.2, says why):

  nota     rate each result for an executive slide: sharpness, framing, visible
           mistakes (boxes on signage, wrong brand colour, duplicates), people.
  recorte  propose the most presentable landscape crop of each result, avoiding
           the mistakes a previous `nota` run listed, and cut it from the photo.

    python scripts/presentacion/revisar_con_claude.py nota --out notas.jsonl res1.jpg res2.jpg
    python scripts/presentacion/revisar_con_claude.py recorte --out recortes.jsonl \\
        --notas notas.jsonl --crops-dir recortes/ res1.jpg

For `recorte`, each result image must be named <image_id>.jpg, and the original is read
from data/interim/normalized_photos/<image_id>.jpg. Answers are appended as JSON lines.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

from facings.data.label_with_claude import find_claude

LEGEND = ("Ves una góndola de adhesivos y selladores en una ferretería de Colombia, procesada por un sistema que "
          "dibuja un recuadro por producto, coloreado por marca: rojo Henkel (Sista, Pattex, Loctite), morado Afix, "
          "naranja Sika, verde Topex, gris Otros, celeste No identificado. Abajo hay una franja con el conteo y el "
          "porcentaje por marca.")

RATE_SYSTEM = LEGEND + """

La foto se va a mostrar en una presentación ejecutiva para explicar cómo funciona el modelo. Juzga con exigencia:
- nitidez y luz: ¿se leen las etiquetas?, ¿hay reflejos fuertes, sombras o desenfoque?
- encuadre: góndola de frente, que llene la foto, ordenada; sin pasillo vacío, techo, piso o desorden.
- aciertos visibles: ¿los recuadros caen sobre productos y no sobre carteles o estantes?, ¿el color coincide con la marca que se ve en el envase? Un error evidente delante de un público resta mucho.
- personas o caras visibles, o datos personales: deben marcarse.
Sé concreto en errores_visibles (qué y dónde). La nota global es para una diapositiva: 9-10 solo si la mostrarías sin dudar."""

RATE_SCHEMA = {"type": "object", "properties": {
    "nota": {"type": "integer", "minimum": 1, "maximum": 10},
    "nitidez": {"type": "integer", "minimum": 1, "maximum": 10},
    "encuadre": {"type": "integer", "minimum": 1, "maximum": 10},
    "aciertos_visibles": {"type": "integer", "minimum": 1, "maximum": 10},
    "personas_o_caras": {"type": "boolean"},
    "errores_visibles": {"type": "string"},
    "resumen": {"type": "string"}},
    "required": ["nota", "nitidez", "encuadre", "aciertos_visibles", "personas_o_caras", "errores_visibles", "resumen"],
    "additionalProperties": False}

CROP_SYSTEM = LEGEND + """ Ignora la franja de leyenda.

Hay que elegir un RECORTE de la foto para una diapositiva ejecutiva que muestre cómo funciona el modelo. El recorte se volverá a procesar tal cual. Debe:
- tener proporción apaisada, de ancho/alto entre 1,4 y 1,9 medido en píxeles de la foto;
- contener 2 o 3 estantes completos, con productos grandes y legibles y al menos 3 marcas, Henkel entre ellas;
- evitar las zonas con errores visibles (te paso la lista de errores que otro revisor encontró), además de carteles, cajas de cartón, accesorios que no son adhesivos y bordes con productos cortados.
Devuelve las coordenadas en fracciones (0 a 1) de la foto SIN la franja de leyenda: x1,y1 arriba a la izquierda y x2,y2 abajo a la derecha."""

CROP_SCHEMA = {"type": "object", "properties": {
    "x1": {"type": "number", "minimum": 0, "maximum": 1}, "y1": {"type": "number", "minimum": 0, "maximum": 1},
    "x2": {"type": "number", "minimum": 0, "maximum": 1}, "y2": {"type": "number", "minimum": 0, "maximum": 1},
    "por_que": {"type": "string"}},
    "required": ["x1", "y1", "x2", "y2", "por_que"], "additionalProperties": False}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["nota", "recorte"])
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--notas", type=Path, default=None, help="For recorte: a nota run, so the crop avoids its mistakes.")
    parser.add_argument("--crops-dir", type=Path, default=None, help="For recorte: where to write <image_id>_recorte.jpg.")
    parser.add_argument("--photos", type=Path, default=Path("data/interim/normalized_photos"))
    parser.add_argument("--effort", default="medium")
    return parser.parse_args()


def ask(binary: str, image: Path, prompt: str, system: str, schema: dict, effort: str) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE_CODE_", "CLAUDE_PID", "CLAUDE_AGENT", "CLAUDE_EFFORT"))}
    with tempfile.TemporaryDirectory() as folder:
        with Image.open(image) as opened:
            copy = opened.convert("RGB")
        copy.thumbnail((1800, 1800))
        copy.save(Path(folder) / "foto.jpg", quality=90)
        done = subprocess.run(
            [binary, "-p", prompt, "--output-format", "json", "--json-schema", json.dumps(schema),
             "--system-prompt", system, "--tools", "Read", "--allowedTools", "Read", "--effort", effort,
             "--no-session-persistence", "--strict-mcp-config", "--setting-sources", "", "--disable-slash-commands"],
            cwd=folder, env=env, capture_output=True, text=True, timeout=400)
    try:
        envelope = json.loads(done.stdout)
        return envelope.get("structured_output") or json.loads(envelope.get("result", "{}"))
    except (json.JSONDecodeError, TypeError):
        return {"error": (done.stdout + done.stderr)[:300]}


def main() -> None:
    args = parse_args()
    binary = find_claude(None)
    notes = {}
    if args.notas and args.notas.exists():
        notes = {json.loads(line)["image"]: json.loads(line) for line in args.notas.read_text().splitlines() if line.strip()}
    for image in args.images:
        image_id = image.stem
        if args.mode == "nota":
            verdict = ask(binary, image, "Lee la imagen foto.jpg con Read y evalúala.", RATE_SYSTEM, RATE_SCHEMA, args.effort)
        else:
            with Image.open(args.photos / f"{image_id}.jpg") as original:
                width, height = original.size
            prompt = (f"Lee foto.jpg con Read. La foto original mide {width}x{height} píxeles (la franja de leyenda de "
                      f"abajo no es parte de la foto). Errores que encontró otro revisor: "
                      f"{notes.get(image_id, {}).get('errores_visibles', 'ninguno registrado')}")
            verdict = ask(binary, image, prompt, CROP_SYSTEM, CROP_SCHEMA, args.effort)
            if args.crops_dir and "x1" in verdict:
                args.crops_dir.mkdir(parents=True, exist_ok=True)
                with Image.open(args.photos / f"{image_id}.jpg") as original:
                    box = (int(verdict["x1"] * width), int(verdict["y1"] * height),
                           int(verdict["x2"] * width), int(verdict["y2"] * height))
                    original.convert("RGB").crop(box).save(args.crops_dir / f"{image_id}_recorte.jpg", quality=95)
        verdict["image"] = image_id
        with args.out.open("a", encoding="utf-8") as file:
            file.write(json.dumps(verdict, ensure_ascii=False) + "\n")
        summary = verdict.get("resumen") or verdict.get("por_que") or verdict.get("error", "")
        print(image_id, verdict.get("nota", ""), summary[:140], flush=True)


if __name__ == "__main__":
    main()
