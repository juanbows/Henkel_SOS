# Documentos históricos

Describen etapas anteriores del proyecto. Sirven como contexto de por qué el
sistema es como es, **no como estado actual**. El estado actual está en
[../ronda8.md](../ronda8.md) y [../continuar-en-otra-maquina.md](../continuar-en-otra-maquina.md).

| Documento | Qué es | Qué quedó viejo |
|---|---|---|
| `investigacion-inicial.md` | investigación de mercado y técnica del arranque (julio) | — |
| `propuesta-modelo-facings-wsl-rtx4060.md` | la propuesta de arquitectura en tres capas | la capa de SKU con FAISS nunca entró en producción y se eliminó el 2026-11-20 |
| `plan-scripts-modelo.md` | el plan de scripts original | varios scripts que nombra ya no existen (ver abajo) |
| `diseno-recoleccion-datos-supabase.md` | diseño del esquema de captura en Supabase | sigue vigente en lo esencial; el esquema real está en `supabase/migrations/` |
| `estado-clasificacion-crops.md`, `estado-clasificacion-crops-batch2.md` | estado del etiquetado de recortes en agosto | lo reemplazan las etiquetas de la ronda 8 |
| `evaluacion-ronda6.md` | por qué la ronda 6 del detector no se promovió | sus configuraciones se eliminaron |

## Qué se eliminó el 2026-11-20, y cómo recuperarlo

Código y datos que no usaba nada. Todo sigue en el historial de git: se recupera con
`git checkout b68a791 -- <ruta>`.

- **La capa de SKU con FAISS.** Construía una galería de referencia y buscaba
  recortes por similitud. Nunca se conectó a la API. Eran
  `src/facings/recognition/{classify_crop,embedding_backbone,index_faiss}.py`,
  `src/facings/data/build_gallery.py`, `data/processed/gallery/` y sus pruebas.
  `crop_detections.py` perdió su opción `--suggest`, que dependía de ella.
- **`src/facings/recognition/train_embeddings.py`.** Entrenó el clasificador anterior,
  `convnext_tiny_sku_embeddings`, que se conserva como respaldo. Lo reemplazó
  `train_brand_classifier.py`.
- **Interfaces de prueba en Streamlit.** Eran `src/facings/app/dashboard.py`, un
  marcador de lugar, y `src/facings/app/crop_review.py`, reemplazada por `review-app/`.
- **Funciones vacías.** `src/facings/shelves/`, con conteo por filas y planograma:
  solo tenían `raise NotImplementedError`.
- **`src/facings/pipeline/retrain_detector.py`.** Era un orquestador duplicado de
  `scripts/train_round.sh`.
- **Configuraciones de experimentos descartados.** YOLO11n y YOLO11m de las rondas
  1 a 4, las rondas 6 y 7, DINOv2 y la de `train_embeddings`.
- **El clasificador alternativo de la demo de septiembre.** Era
  `runs/recognition/convnext_725_alternativo/`, con `runs/reports/demo_725.jpg`.
- **`FACINGS/bajar_imagenes.py`.** Lo reemplaza `src/facings/data/download_packshots.py`,
  que lee el mismo CSV.
- **El primer frontend**, de agosto. Nunca estuvo en git y lo reemplazó `web/`. Hay una
  copia de su código fuera del repositorio, en
  `/home/respaldos-henkel-sos/frontend_v1_2026-08-10.tar.gz`, en la máquina original.
