# Henkel SOS

Mide el *share of shelf* de Henkel en góndolas de adhesivos y selladores de
ferreterías en Colombia. A partir de una foto, el sistema hace cuatro cosas:
1. detecta cada producto;
2. lee de qué marca es (Afix, Henkel, Sika, Topex, Otros o «No identificado»);
3. descarta lo que no es producto, como carteles, precios y estantes, y deja una
   sola caja por producto;
4. devuelve el porcentaje de cada marca.

Trabaja a nivel de marca, no de SKU.

## Estado (2026-11-20)

| | |
|---|---|
| Detector activo | `round8_e30`: YOLO11s, en `runs/detect/runs/detection/round8_e30/weights/best.pt` |
| Clasificador activo | `brand_r8_v2`: ConvNeXt-tiny con la clase «No producto», en `runs/recognition/brand_r8_v2/` |
| Error del share por marca | **1,80 puntos** por foto en el test ciego (antes 8,58) |
| Error del share de Henkel | **2,55 puntos** (antes 14,05) |
| Acierto de marca por producto | 89,3 % (antes 64,4 %) |
| Productos encontrados | 93,1 % (antes 76,5 %) |

Los números salen de un **test ciego** de 8 fotos que nunca se usaron para entrenar
ni para elegir umbrales. Cómo se llegó, qué mide cada cifra y sus límites:
[docs/ronda8.md](docs/ronda8.md).

## Arrancar

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env                       # credenciales de Supabase
cp web/.env.local.example web/.env.local

python scripts/preparar_demo.py            # baja el backbone de timm y verifica todo
python -m uvicorn facings.app.api:app --host 0.0.0.0 --port 8000
cd web && npm install && npm run dev       # http://localhost:3000
```

Para una sola foto sin levantar nada:

```bash
python -m facings.pipeline.shelf_share --photo runs/reports/GONDOLA_CALLE80.jpg
python scripts/render_demo.py --local --photo <foto.jpg> --output <resultado.jpg>   # la imagen con los recuadros
```

Hace lo mismo que la API (2560 px con TTA, conf 0,25, filtro «No producto» en 0,3 y
limpieza de duplicados), pero no guarda nada en Supabase.

Pruebas: `python -m pytest`.

## Estructura

```text
src/facings/
  app/            API FastAPI que usa la aplicación web (POST /api/captures)
  detection/      detector YOLO: inferencia, entrenamiento, registro del modelo activo, volcado de detecciones
  recognition/    clasificador de marca: dataset, entrenamiento, inferencia y filtro «No producto»
  data/           ingesta de fotos y zips, normalización, selección y etiquetado de recortes, datasets
  pipeline/       share de una foto, evaluación en el test ciego, comparación de detectores
  db/             cliente de Supabase
configs/          configuraciones de entrenamiento (r8 = actuales; round5 = respaldo)
scripts/          demo, despliegue, ingesta de zips y operación de trabajos largos (r8_*.sh)
tests/            pytest
web/              aplicación web principal (Next.js), desplegada en Vercel
review-app/       aplicación de revisión de recortes para el equipo (Next.js + Supabase)
supabase/         migraciones del esquema
deploy/           API en Docker: huggingface/ (Space) y oracle/ (VM gratis)
data/raw/campo/   fotos de campo de los lotes 1-3 y de la calle 80 (en git)
data/raw/exportes_whatsapp/   zips del grupo de WhatsApp (11 GB, fuera de git)
data/interim/     recortes, etiquetas y test ciego (lo valioso, en git; ver .gitignore)
runs/             modelos y reportes (solo los activos, los de respaldo y los reportes van a git)
docs/             documentación; docs/historico/ guarda los documentos de etapas anteriores
```

## Documentación

| Documento | Para qué |
|---|---|
| [docs/ronda8.md](docs/ronda8.md) | cómo se construyó el sistema actual, con todas las cifras y cómo reproducirlo |
| [docs/bitacora-ronda8.md](docs/bitacora-ronda8.md) | qué pasó, en orden, del 6 al 20 de noviembre: decisiones, errores y correcciones |
| [docs/presentacion.md](docs/presentacion.md) | las fotos para la presentación, cómo se eligieron y qué destapó la búsqueda |
| [docs/continuar-en-otra-maquina.md](docs/continuar-en-otra-maquina.md) | qué está en el repo y qué no, y cómo seguir desde un clon limpio |
| [docs/demo-calle80.md](docs/demo-calle80.md) | correr la demostración de la calle 80 |
| [docs/despliegue-api-gratis.md](docs/despliegue-api-gratis.md), [deploy/oracle/README.md](deploy/oracle/README.md) | publicar la API |
| [docs/despliegue-vercel.md](docs/despliegue-vercel.md) | la aplicación web en Vercel |
| [docs/supabase-cli-setup.md](docs/supabase-cli-setup.md) | la CLI de Supabase |
| [docs/historico/](docs/historico/) | propuesta inicial, planes y evaluaciones de rondas anteriores; útiles como contexto, no como estado |

## Volver al sistema anterior

Hay que revertir dos cosas:
1. **El detector:** `runs/detection/active_model.json`. El puntero anterior está en
   `runs/detection/active_model.before_round8_e30.json` (fuera de git; también en el
   historial, commit `b68a791`).
2. **El clasificador:** `BRAND_CHECKPOINT_DIR` en `src/facings/app/api.py`, que hay
   que devolver a `runs/recognition/convnext_tiny_sku_embeddings`.

Los pesos de los dos modelos anteriores siguen en el repositorio.
