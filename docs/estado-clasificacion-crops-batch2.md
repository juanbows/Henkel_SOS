# Estado de la clasificación de crops (SKU) — lote 2

Continuación de [estado-clasificacion-crops.md](estado-clasificacion-crops.md) (lote 1, 1,920 crops revisados por Claude). Este lote usa **63 fotos nuevas** que el usuario dejó en `nuevos crops/` (mejor calidad que el lote original: WhatsApp + fotos directas, hasta 8MB cada una).

## Qué se hizo

1. `normalize_photos.py` sobre `nuevos crops/` → 63 fotos nuevas normalizadas (`photo_000208` a `photo_000270`), fusionadas al reporte canónico sin pisar las 213 anteriores.
2. `crop_detections.py --mode from_predictions --conf 0.6` sobre esas 63 fotos → **4,025 crops** en `data/interim/crops/nuevos_crops/` (manifest con sugerencia FAISS por crop).
3. Claude revisó visualmente los **1,144 crops del bucket `unknown`** (donde FAISS no tuvo ninguna sugerencia con score ≥0.4), armando grillas de 30 crops por imagen y leyendo marca/producto/color/tipo de envase directamente del empaque, igual que el lote 1. Resultado en `data/interim/crops/claude_labels_batch2.csv`.

Los otros dos buckets del lote nuevo (`predicted`: 501 crops, `low_confidence`: 2,380 crops) **no se revisaron todavía** — quedan pendientes si se decide seguir.

## Resultado (sobre los 1,144 crops revisados)

| categoría | cantidad | % |
|---|---:|---:|
| Marca legible con certeza | 458 | 40.0% |
| Probable (color/patrón, sin texto legible) | 194 | 17.0% |
| Sin marca identificable | 424 | 37.1% |
| Falso positivo del detector | 68 | 5.9% |

Mejora real frente al lote 1 (38.7% legible) — consistente con que estas fotos son de mejor calidad, aunque la ganancia es modesta porque el estante fotografiado está muy cargado y varios productos siguen quedando chicos/borrosos en la foto final.

## Marcas identificadas (conteo de crops, legible + probable)

- **Sista**: 192 — líneas: General, FT 101, F107/F121 (coincide con SKU 305517 ya en la galería), Vidrio y Aluminio, Baño y Cocina, NeoPlus, Europlus, Duroplus, Multiflex, Silicon
- **Sika**: 168 — líneas: SikaSeal-171, SikaFlex (1a, 411, 415, 416, 11FC, Plus), SikaMur Universal, Sika Boom (I/M), Universal, Cona Universal
- **Afix**: 130 — líneas: PL285, PL85, Pegadit, Pegabit, Niflex, Artemax, Impermeabilizante, Multiflex, MFL-60, MR-60/Campeón MR-60, El Montador Profesional
- **Topex**: 83 — pegante en balde, Espuma Expansiva Poliuretano
- **Pattex**: 43 — No Más Clavos, Uno Para Todo Universal
- **Soudal**: 28 — Silirub, Fix All (Crystal/High Tack/Tack), Repair Express
- **Pega Stic**: 6 (marca nueva, no vista en el lote 1)
- **Loctite**: 1 (solo "probable", texto parcial — no confirmado con certeza)
- **WD-40**: 1 (visible en una caja de embalaje, no en un facing individual)

También aparecieron 2-3 nombres de producto sin marca comercial confirmada ("Super Cryl"/"Super Cristal", "Adhesivo Adiós a los Clavos", una línea "XL") — texto parcial legible pero no suficiente para identificar el fabricante con certeza.

## Por qué el resto sigue sin marca

Igual que en el lote 1: los crops más chicos (muchos <100px de ancho, estante muy cargado con productos pequeños al fondo) no tienen resolución suficiente para leer texto aunque la foto original sea mejor. No es un problema del método — es resolución de origen a nivel de crop individual, no de la foto completa.

## Siguiente paso

`claude_labels_batch2.csv` es un archivo aparte — no tocó `manifest.csv` ni movió ningún crop de `nuevos_crops/`. Antes de usar esto para `build_gallery.py` / `train_embeddings.py`, alguien tiene que:
1. Revisar los 458+194 crops con marca (legible + probable) y confirmar/corregir en `crop_review.py`, moviéndolos a `data/interim/crops/validated/<sku_id>/`.
2. Decidir qué `sku_id` usar para las líneas de producto nuevas identificadas aquí que no están en `data/raw/metadata/skus.csv` todavía (ej. Sika SikaFlex-415, Afix Pegadit, Sista FT101, Soudal Fix All, etc. — son productos reales pero no tienen fila en el catálogo de SKUs).
