# Continuar el proyecto en otra máquina

Estado al 2026-09-16. Todo lo que sigue está en el repo remoto; no hace falta
copiar nada a mano entre máquinas.

## Qué está en el repo y qué no

| | Dónde | Nota |
|---|---|---|
| Fotos crudas de campo | `fotos train/`, `nuevos crops/`, `nuevasfotos/` | 306 fotos en total |
| Crops revisados a mano | `data/interim/crops/pending/`, `nuevos_crops/` | ~19 000 archivos |
| Veredictos humanos | `data/interim/crops/claude_labels*.csv` | 3142 con veredicto product / no-product |
| Cajas de esos crops | `data/interim/crops/reviewed_boxes.csv` | coordenadas exactas, ver abajo |
| Detector activo | `runs/detect/runs/detection/round5_clean/weights/best.pt` | 19 MB, es el que sirve la API |
| Puntero de modelo | `runs/detection/active_model.json` | apunta al peso de arriba |
| Clasificador de marcas | `runs/recognition/convnext_tiny_sku_embeddings/` | `best.pt` es solo la cabeza (~32 KB) |
| Clasificador alternativo | `runs/recognition/convnext_725_alternativo/` | el de 72,5 %; ver `docs/demo-calle80.md` |
| Entregable de la demo | `runs/reports/GONDOLA_CALLE80.jpg` y `demo_calle80_final.jpg` | la fotografía que se sube y lo que devuelve |
| **Fotos normalizadas** | *no está* | se regenera, ver paso 3 |
| **Dataset YOLO** | *no está* | se regenera, ver paso 4 |
| **Pesos de rondas rechazadas** | *no está* | round6_sept perdió; `docs/evaluacion-ronda6.md` dice por qué |
| Imagen Docker de la API | `deploy/huggingface/` | Dockerfile CPU + requirements minimo; se construye, no viaja |
| Script de despliegue | `scripts/desplegar_api_hf.py` | publica la API en un Space; necesita `HF_TOKEN` en `.env` |

Los secretos nunca se suben: `.env`, `web/.env.local` y `review-app/.env.local`
están en `.gitignore`. En la máquina nueva se copian desde los `.example`
correspondientes y se completan a mano.

## Puesta en marcha

```bash
git clone https://github.com/juanbows/Henkel_SOS.git
cd Henkel_SOS

# 1. entorno de Python (necesita GPU NVIDIA para entrenar; inferencia anda en CPU, lenta)
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/check_gpu.py

# 2. secretos
cp .env.example .env            # completar con las credenciales de Supabase
cp web/.env.local.example web/.env.local

# 3. regenerar las fotos normalizadas (306, ~2 min). Una corrida por carpeta de
#    origen, en este orden: la numeración photo_NNNNNN depende de él, y los
#    reviewed_boxes/claude_labels referencian esos nombres. El dedup por sha256
#    (_hash_manifest.csv) hace que repetir una corrida sea inofensivo.
python -m facings.data.normalize_photos --input "fotos train" \
  --report runs/reports/normalize_photos_summary.csv
python -m facings.data.normalize_photos --input "nuevos crops" \
  --report runs/reports/normalize_photos_summary_batch3.csv
python -m facings.data.normalize_photos --input nuevasfotos \
  --report runs/reports/normalize_sept.csv

# 4. regenerar el dataset de entrenamiento (solo si vas a entrenar, ~10 min de GPU)
scripts/train_round.sh round7 configs/detection_round6.yaml   # ver "Entrenar" abajo
```

Para levantar la app en local:

```bash
python -m uvicorn facings.app.api:app --host 0.0.0.0 --port 8000   # API
cd web && npm install && npm run dev                              # front en :3000
```

`--host 0.0.0.0` no es opcional: atado solo al loopback, un navegador que corre
fuera de ese entorno (Windows sobre WSL) no llega a la API y la pantalla de
análisis se queda esperando.

La API tarda entre 4 y 14 s por foto según si el modelo ya está caliente.

## Verificar que quedó bien

```bash
python -m facings.detection.evaluate_against_review \
  --weights runs/detect/runs/detection/round5_clean/weights/best.pt \
  --limit-photos 10
```

Sobre las 180 fotos completas, round5_clean tiene que dar **144/180 falsos
positivos (80.0%)** y **2931/2962 productos (99.0%)**. Si da otra cosa, algo de
la cadena cambió.

`reviewed_boxes.csv` se puede reconstruir en cualquier momento con
`python -m facings.data.locate_reviewed_crops` (~2 min, sin GPU): ubica cada crop
revisado dentro de su foto por template matching. Está versionado solo para
ahorrar ese paso.

## Entrenar una ronda nueva

```bash
scripts/train_round.sh round7 configs/detection_round7.yaml
python -m facings.detection.evaluate_against_review \
  --weights runs/detect/runs/detection/round5_clean/weights/best.pt \
             runs/detect/runs/detection/round7/weights/best.pt
```

Promover **solo** si gana en las dos medidas: mAP50-95 (+0.01 mínimo, vía
`facings.detection.model_registry`) y la evaluación humana de arriba. Si se
promueve, hay que subir el peso nuevo a mano porque `runs/**` está ignorado:

```bash
git add -f runs/detect/runs/detection/round7/weights/best.pt runs/detection/active_model.json
```

## Despliegue (estado al 2026-09-16)

| Qué | Dónde | Estado |
|---|---|---|
| Frontend principal | <https://henkel-sos.vercel.app> | desplegado y funcionando |
| App de revisión de recortes | <https://henkel-sos-review.vercel.app> | desplegada, autónoma (habla directo con Supabase) |
| API de inferencia | Oracle Cloud Always Free | **preparada, pendiente de que exista la VM** |

**Lo que hay que saber antes de tocar nada:** la API **no puede** correr en
Vercel. Sus funciones topan en 250 MB descomprimidos y solo torch pesa 1,2 GB.
No es configurable, es un límite de la plataforma.

El dato que habilita cualquier alternativa CPU es el mismo: **la inferencia en
CPU tarda ~9-11 s y devuelve exactamente el mismo resultado que en GPU** (158
caras sobre la foto de la demo, mismo reparto por marca), con un pico de
976 MB de RAM. La documentación vieja decía "minutos" y estaba mal.

**Hugging Face Spaces se probó primero y se descartó** (2026-09-16): Spaces
con SDK Docker dejó de estar en el plan gratuito, ahora pide suscripción PRO
($9/mes). El Dockerfile que se armó para eso (`deploy/huggingface/`) no se
tiró — es genérico y sirve igual para cualquier Docker host, así que es el
mismo que usa la alternativa de abajo sin modificarlo.

**Se optó por Oracle Cloud Always Free** en su lugar: gratis para siempre (no
es una prueba con fecha de vencimiento), 4 OCPU / 24 GB en el tier gratis —
de sobra. La diferencia es que no hay un botón "deploy": hay que crear la
cuenta y la VM a mano en la consola de Oracle (paso humano, no
automatizable), y recién ahí un script hace el resto — instala Docker, abre
el firewall del sistema operativo, y levanta la API detrás de Caddy con HTTPS
automático (via `sslip.io`, sin comprar un dominio). Todo el detalle está en
`deploy/oracle/README.md`.

Si en algún momento se prefiere volver al camino de Hugging Face (pagando
PRO), `docs/despliegue-api-gratis.md` y `scripts/desplegar_api_hf.py` siguen
intactos y funcionando. Lo específico de Vercel, en `docs/despliegue-vercel.md`.

**Para la presentación esto no cambia nada:** `docs/demo-calle80.md` sigue
mandando usar la API local, porque un Space dormido tarda en despertar y depende
del wifi de la sala.

## Dónde está el proyecto parado

El self-training tocó techo. La ronda 6 sumó 36 fotos frescas de otra tienda y no
mejoró nada: las fotos nuevas entran con las etiquetas que el propio modelo
inventó, así que le confirman lo que ya cree, errores incluidos.

Lo único que bajó los falsos positivos de verdad fueron los 180 negativos
verificados a mano de la ronda 5, y son el 0.36% de las ~50 000 cajas de
entrenamiento. Con esa proporción, el 80% de los falsos positivos verificados
sigue vivo.

La palanca para el próximo salto es más revisión humana, no más fotos. Para eso
está `review-app/` (app independiente, etiquetado anónimo). Con ~1000 negativos
marcados en vez de 180 el efecto sería otro.

El clasificador de marcas es otra historia: pasó de 61.9% a **85.6%** rescatando
4.218 recortes que ya estaban en el proyecto sin etiquetar. El modelo propuso los
candidatos y cada clase se verificó en hoja de contacto antes de aceptarla —
Henkel 50/50, Sika 50/50, Afix 49/50, todos por encima de 0.85 de confianza. Eso
es etiquetado asistido, no self-training: la diferencia es que alguien miró las
imágenes, que es justo lo que faltó en las rondas 6 y 7.

Hoy son seis clases: Henkel 85.2%, Afix 96.3%, Sika 83.1%, Topex 85.7%,
No identificado 73.7% y Otros 56.1%. **Otros es lo que queda flojo** — se quedó en
159 ejemplos mientras las demás se triplicaron. Hay 147 candidatos sin verificar
para esa clase, que es el próximo paso obvio y barato.

"No identificado" se probó para minar y se descartó: su banda mide ~78% de
precisión, con topex y Pattex perfectamente legibles marcados como ilegibles. Una
etiqueta falsa de ilegible enseña a abstenerse cuando la marca sí se lee, que es
el error opuesto al que esa clase existe para evitar.
