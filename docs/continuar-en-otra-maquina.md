# Continuar el proyecto en otra máquina

Estado al 2026-11-20. Qué está en el repositorio, qué no está y cómo dejar una
máquina nueva igual que la original.

## Qué está en el repo y qué no

| | Dónde | En git |
|---|---|---|
| Código, configuraciones, pruebas | `src/`, `configs/`, `tests/`, `scripts/` | sí |
| Detector activo | `runs/detect/runs/detection/round8_e30/weights/best.pt` (19 MB) | sí |
| Puntero al detector activo | `runs/detection/active_model.json` | sí |
| Clasificador activo | `runs/recognition/brand_r8_v2/` (`best.pt` de 30 MB + `model_meta.json`) | sí |
| Modelos anteriores, para volver atrás | `round5_clean` y `convnext_tiny_sku_embeddings` | sí |
| Fotos de campo de los lotes 1-3 y de la calle 80 (319) | `data/raw/campo/` | sí |
| Etiquetas de la ronda 8 y test ciego | `data/interim/crops/r8_*.csv`, `data/interim/crops/r8_api/`, `data/interim/blind_test/*.csv` y `*.parquet` | sí |
| Recortes revisados de rondas anteriores | `data/interim/crops/{pending,validated,rejected,nuevos_crops}/` | sí |
| Reportes (índice de fotos, splits, normalización, test ciego) | `runs/reports/*.csv`, `runs/reports/blind_*.json` | sí |
| Fotos para la presentación y cómo se eligieron | `runs/reports/presentacion/`, [presentacion.md](presentacion.md) | sí |
| **Zips de WhatsApp (2.329 fotos más)** | `data/raw/exportes_whatsapp/` | **no**: 11 GB |
| **Fotos normalizadas** (`photo_000001` a `photo_002586`) | `data/interim/normalized_photos/` | **no**: 8 GB; se copian o se regeneran |
| **Datasets de entrenamiento** | `data/processed/` | **no**: se regeneran |
| **Detecciones de todas las fotos** | `runs/reports/detections_round5_clean.parquet` | **no**: se regenera |
| Secretos | `.env`, `web/.env.local`, `review-app/.env.local` | **nunca** |

## Puesta en marcha

```bash
git clone https://github.com/juanbows/Henkel_SOS.git
cd Henkel_SOS

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/check_gpu.py

cp .env.example .env                     # credenciales de Supabase, copiadas a mano
cp web/.env.local.example web/.env.local

python scripts/preparar_demo.py          # baja el backbone de timm (~110 MB) y verifica
python -m pytest
```

Con eso ya corren la API y la aplicación, porque los modelos activos viajan en el
repositorio:

```bash
python -m uvicorn facings.app.api:app --host 0.0.0.0 --port 8000   # API
cd web && npm install && npm run dev                              # front en :3000
```

`--host 0.0.0.0` no es opcional. Atado solo al loopback, un navegador que corre fuera
de ese entorno (Windows sobre WSL) no llega a la API y la pantalla de análisis se
queda esperando.

En GPU, la API tarda unos 2 segundos por foto con el modelo caliente. En CPU tarda
bastante más, y no está medido con los modelos actuales.

## Para entrenar o evaluar: las fotos

Entrenar y casi toda la evaluación trabajan sobre `data/interim/normalized_photos/`,
con nombres `photo_NNNNNN`. Todas las etiquetas del proyecto apuntan a esos nombres,
así que la numeración tiene que quedar idéntica.

**Lo más seguro: copiar la carpeta** desde la máquina original (8 GB) y verificar
con los reportes de normalización:

```bash
rsync -a --info=progress2 original:"/home/PROYECTO facings/data/interim/normalized_photos/" data/interim/normalized_photos/
ls data/interim/normalized_photos | grep -c '^photo_'   # 2586
```

**Si no hay acceso a la máquina original: regenerarla.** La numeración depende del
orden de las corridas, y este es el orden en que se hicieron. Nada se renumera dos
veces: el sha256 de cada foto ya copiada queda en `_hash_manifest.csv`.

```bash
N=facings.data.normalize_photos
python -m $N --input data/raw/campo/lote1_fotos_train  --report runs/reports/normalize_photos_summary.csv        # 000001-000207
python -m $N --input data/raw/campo/lote2_nuevos_crops --report runs/reports/normalize_photos_summary_batch3.csv # 000208-000270
python -m $N --input data/raw/campo/lote3_nuevasfotos  --report runs/reports/normalize_sept.csv                 # 000271-000306
python -m $N --input data/raw/campo/calle80            --report runs/reports/normalize_calle80.csv              # 000307-000313
```

Las fotos de WhatsApp (`photo_000314` a `photo_002586`) necesitan los zips en
`data/raw/exportes_whatsapp/`. El índice y la selección ya están en el repositorio,
así que no hace falta volver a decidir qué foto entra: solo extraer, enlazar las
aceptadas y normalizarlas.

```bash
python -m facings.data.extract_photo_export \
  --zip "data/raw/exportes_whatsapp/WhatsApp Chat - Registro Fotografico 👊🏻.zip" \
  --zip "data/raw/exportes_whatsapp/FOTOS DESDE EL 8 OCTUBRE.zip" \
  --output data/raw/registro_fotografico --report /tmp/extract.csv
python -m facings.data.extract_photo_export \
  --zip "data/raw/exportes_whatsapp/fotos 6nov en adelante.zip" \
  --output data/raw/registro_fotografico_6nov --report /tmp/extract_6nov.csv
```

Después hay que enlazar las aceptadas en el mismo orden en que se normalizaron.
`runs/reports/normalize_registro.csv` tiene, por cada `photo_NNNNNN`, el nombre de su
foto de origen:

```python
import os, pandas as pd
from pathlib import Path
m = pd.read_csv("runs/reports/normalize_registro.csv")
for row in m.itertuples():
    src = Path(row.source_path)                       # data/raw/registro_aceptadas[_6nov]/<nombre>
    raw = Path("data/raw/registro_fotografico" + ("_6nov" if "_6nov" in src.parent.name else "")) / src.name
    src.parent.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        os.symlink(raw.resolve(), src)
```

Y se normaliza:

```bash
python -m facings.data.normalize_photos --input data/raw/registro_aceptadas      --report /tmp/n1.csv
python -m facings.data.normalize_photos --input data/raw/registro_aceptadas_6nov --report /tmp/n2.csv
```

Para comprobar que quedó igual, compara `/tmp/n1.csv` y `/tmp/n2.csv` contra
`runs/reports/normalize_registro.csv`: mismo `source_path`, mismo `normalized_name` y
mismo `sha256`.

**El test ciego** necesita además sus 8 fotos enlazadas:

```bash
mkdir -p data/interim/blind_test/photos
for id in $(tail -n +2 data/interim/blind_test/blind_photos.csv | cut -d, -f1); do
  ln -sf "$PWD/data/interim/normalized_photos/$id.jpg" data/interim/blind_test/photos/; done
python -m facings.pipeline.evaluate_blind_products \
  --detector-labels data/interim/blind_test/labels_round8_2560.csv
```

Tiene que dar un error de share de **1,80 puntos** y 1.441 productos encontrados. Si
da otra cosa, algo de la cadena cambió.

## Entrenar

Todo está en [ronda8.md](ronda8.md): la receta de cada modelo, los dos pasos que
quedaron listos (clasificador v3 y afinado del detector) y cómo compararlos. La
regla es una sola: **se promueve solo lo que le gana al sistema activo en el test
ciego.**

Si se promueve un detector, el peso nuevo hay que agregarlo a mano, porque `runs/**`
está ignorado:

```bash
git add -f runs/detect/runs/detection/<ronda>/weights/best.pt runs/detection/active_model.json
```

Si se promueve un clasificador, hay que tocar varios lugares:
1. `BRAND_CHECKPOINT_DIR` en `src/facings/app/api.py`;
2. `DEFAULT_BRAND_CHECKPOINT` en `src/facings/pipeline/shelf_share.py`;
3. `scripts/preparar_demo.py`;
4. `deploy/huggingface/Dockerfile` y `scripts/desplegar_api_hf.py`;
5. las reglas de `.gitignore`.

Hay que quitarle el optimizador al peso antes de versionarlo (de 76 a 19 MB, mismas
detecciones):

```bash
python -c "from ultralytics.utils.torch_utils import strip_optimizer; strip_optimizer('<ruta>/best.pt')"
```

## Despliegue

| Qué | Dónde | Estado |
|---|---|---|
| Aplicación web | <https://henkel-sos.vercel.app> | desplegada; llama a la API local |
| App de revisión de recortes | <https://henkel-sos-review.vercel.app> | desplegada, habla directo con Supabase |
| API de inferencia | Oracle Cloud Always Free (`deploy/oracle/`) o un Space de Hugging Face (`deploy/huggingface/`) | preparada, sin desplegar |

**La API no puede correr en Vercel.** Sus funciones topan en 250 MB descomprimidos y
solo torch pesa 1,2 GB. Las dos alternativas usan el mismo Dockerfile, que ya copia
los modelos activos:
- **Hugging Face Spaces con Docker** pide plan PRO.
- **Oracle Always Free** es gratis, pero la VM se crea a mano en la consola. El resto
  lo hace `deploy/oracle/setup_vm.sh`.

**El rendimiento en CPU con los modelos actuales no está medido.** El detector nuevo
conserva bastantes más cajas por foto, y el clasificador recorta cada una. Hay que
medirlo antes de elegir la máquina.

## Dónde está parado el proyecto

**Hecho.** El sistema activo baja el error del share de 8,58 a 1,80 puntos en el test
ciego, contando productos físicos. Lo que movió la aguja, en orden:
1. una medida honesta (el test ciego);
2. la receta del clasificador: afinar la última etapa y no recortar los tubos;
3. reemplazar las reglas geométricas por una clase «No producto»;
4. un detector entrenado con 1.923 fotos limpiadas caja por caja, más la limpieza de
   duplicados que ese detector necesita.

**Qué sigue**, de más barato a más caro:
1. **Terminar el clasificador v3.** Ya tiene el dataset. Duplica los ejemplos de
   «Otros», que sigue siendo la clase más floja.
2. **El afinado corto del detector.** Está configurado, en 10 épocas.
3. **Medir la API en CPU** y desplegarla.
4. **Ampliar el test ciego.** 8 fotos dan intervalos anchos, y las etiquetas son de
   Claude, no de una persona. Unas cuantas fotos revisadas por el equipo en
   `review-app/` le darían una referencia humana.
