"""Deja la máquina lista para la demo y verifica que de verdad lo esté.

Existe por una razón concreta: el `best.pt` del clasificador pesa ~30 MB porque
guarda solo lo entrenado (la última etapa y la cabeza). El resto del backbone ConvNeXt no está en el repositorio
-- son pesos estándar de timm -- y se descarga de HuggingFace la primera vez que
se carga el modelo. En una máquina recién clonada eso significa que **el primer
arranque de la API necesita internet**, y en la sala de un evento eso puede no
estar disponible.

Este script fuerza esa descarga y después comprueba, sin red, que todo lo que la
demostración necesita esté presente y sea utilizable.

    python scripts/preparar_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

CHECKPOINT = Path("runs/recognition/brand_r8_v2")
DETECTOR = Path("runs/detect/runs/detection/round8_e30/weights/best.pt")
FOTO = Path("runs/reports/GONDOLA_CALLE80.jpg")
ESPERADA = Path("runs/reports/demo_calle80_final.jpg")

fallos: list[str] = []


def check(nombre: str, ok: bool, detalle: str = "") -> None:
    print(f"  {'OK   ' if ok else 'FALLA'}  {nombre}{'  ' + detalle if detalle else ''}")
    if not ok:
        fallos.append(nombre)


def main() -> None:
    print("Archivos\n")
    check("detector", DETECTOR.exists(), f"{DETECTOR.stat().st_size // 2**20 if DETECTOR.exists() else 0} MB")
    check("clasificador", (CHECKPOINT / "best.pt").exists())
    check("clases", (CHECKPOINT / "classes.json").exists())
    check("fotografía de la demo", FOTO.exists())
    check("imagen de referencia", ESPERADA.exists())

    env = Path(".env")
    tiene_supabase = env.exists() and "SUPABASE_SERVICE_ROLE_KEY=" in env.read_text() \
        and env.read_text().split("SUPABASE_SERVICE_ROLE_KEY=")[1].split("\n")[0].strip() != ""
    check(".env con credenciales de Supabase", tiene_supabase,
          "" if tiene_supabase else "-> copiar de .env.example y completar")

    print("\nModelos (descarga el backbone si falta; acá hace falta internet)\n")
    try:
        import torch
        from facings.detection.inference_service import load_detector
        from facings.recognition.classify_brand import load_model

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        check("GPU disponible", dev == "cuda",
              "" if dev == "cuda" else "-> va a correr en CPU, mucho más lento")

        load_detector(DETECTOR)
        check("detector carga", True)

        _, clases = load_model(CHECKPOINT, dev)
        check("clasificador carga", True, f"{len(clases)} clases: {', '.join(clases)}")
    except Exception as exc:  # noqa: BLE001 - el mensaje es el resultado útil
        check("carga de modelos", False, f"-> {type(exc).__name__}: {exc}")

    print()
    if fallos:
        print(f"FALTA RESOLVER: {', '.join(fallos)}")
        sys.exit(1)
    print("Todo listo. La demo puede correr sin internet a partir de acá.")
    print("\n  python -m uvicorn facings.app.api:app --host 0.0.0.0 --port 8000")
    print("  cd web && npm run dev")


if __name__ == "__main__":
    main()
