"""Publica la API de inferencia en un Space de Hugging Face (CPU, gratis).

Por que existe: Vercel no puede correr esta API -- sus funciones topan en 250 MB
y solo torch pesa 1,2 GB -- asi que el frontend desplegado ahi se queda sin
backend. Un Space con SDK docker no tiene ese tope, es gratuito y permanente.

Necesita un token de escritura de HuggingFace en .env:

    HF_TOKEN=hf_...

Sacalo de https://huggingface.co/settings/tokens (tipo "Write"). El token no se
imprime nunca, igual que las credenciales de Supabase.

    python scripts/desplegar_api_hf.py [--space usuario/nombre]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi

# (ruta local, ruta dentro del Space). El Dockerfile va a la raiz porque es donde
# Spaces lo busca; el resto conserva su ruta para que los COPY sigan sirviendo.
ARCHIVOS = [
    (Path("deploy/huggingface/Dockerfile"), "Dockerfile"),
    (Path("deploy/huggingface/README.md"), "README.md"),
    (Path("deploy/huggingface/requirements.txt"), "deploy/huggingface/requirements.txt"),
    (Path("runs/detection/active_model.json"), "runs/detection/active_model.json"),
    (
        Path("runs/detect/runs/detection/round8_e30/weights/best.pt"),
        "runs/detect/runs/detection/round8_e30/weights/best.pt",
    ),
] + [
    # model_meta.json dice qué capas trae el best.pt y cómo preprocesar: sin él la
    # API cargaría el checkpoint parcial como si fuera solo la cabeza.
    (Path("runs/recognition/brand_r8_v2") / nombre, f"runs/recognition/brand_r8_v2/{nombre}")
    for nombre in ("best.pt", "classes.json", "model_meta.json")
]

# Sin estas la API levanta pero devuelve 502 al guardar la captura. Viajan como
# secretos del Space: quedan como variables de entorno del contenedor, no en el
# repositorio publico del Space.
SECRETOS = ["SUPABASE_URL", "SUPABASE_SERVICE_ROLE_KEY", "SUPABASE_ANON_KEY"]


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--space", default=None, help="usuario/nombre; por defecto <tu-usuario>/henkel-sos-api")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        sys.exit("Falta HF_TOKEN en .env. Sacalo de https://huggingface.co/settings/tokens (tipo Write).")

    api = HfApi(token=token)
    usuario = api.whoami()["name"]
    space_id = args.space or f"{usuario}/henkel-sos-api"
    print(f"Usuario HuggingFace: {usuario}\nSpace: {space_id}\n")

    faltan = [str(local) for local, _ in ARCHIVOS if not local.exists()]
    if faltan:
        sys.exit("Faltan archivos:\n  " + "\n  ".join(faltan))

    api.create_repo(space_id, repo_type="space", space_sdk="docker", exist_ok=True)
    print("Space listo.\n")

    # Los secretos primero: si el build termina antes de que existan, el
    # contenedor arranca sin credenciales y el primer analisis devuelve 502.
    puestos = []
    for clave in SECRETOS:
        valor = os.environ.get(clave, "").strip()
        if valor:
            api.add_space_secret(space_id, clave, valor)
            puestos.append(clave)
    print(f"Secretos cargados: {', '.join(puestos) if puestos else 'ninguno'}")
    for clave in SECRETOS:
        if clave not in puestos:
            print(f"  aviso: {clave} no esta en .env; sin el, guardar la captura va a fallar")
    print()

    for local, remoto in ARCHIVOS:
        api.upload_file(
            path_or_fileobj=str(local), path_in_repo=remoto,
            repo_id=space_id, repo_type="space",
        )
        print(f"  subido  {remoto}  ({local.stat().st_size / 2**20:.1f} MB)")

    url = f"https://{usuario.lower()}-{space_id.split('/')[1]}.hf.space"
    print("\nListo. El Space esta construyendo (unos 10 min la primera vez).")
    print(f"  Progreso: https://huggingface.co/spaces/{space_id}")
    print(f"  API:      {url}")
    print("\nCuando /health responda, apuntar el frontend:")
    print("  cd web && vercel env rm NEXT_PUBLIC_API_BASE_URL production --yes")
    print(f"  printf '{url}' | vercel env add NEXT_PUBLIC_API_BASE_URL production")
    print("  vercel deploy --prod")


if __name__ == "__main__":
    main()
