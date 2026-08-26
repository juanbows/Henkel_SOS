# Estado de la clasificación de crops (SKU)

## Qué se hizo

Claude revisó visualmente 1,920 de los 4,456 crops en el bucket `unknown`
de `data/interim/crops/pending/manifest.csv` (los que el lookup FAISS del
bootstrap no pudo emparejar con ningún SKU del catálogo), armando grillas
de 30 crops por imagen y leyendo marca/producto/color/tipo de envase
directamente del empaque. Resultado en `data/interim/crops/claude_labels.csv`.

Desglose de confianza (ver columna `brand_text`):

- **38.7%** — texto de marca legible en el empaque (alta confianza).
- **25.4%** — solo por color/patrón visual, sin texto legible (marcado
  `"(probable)"` — tratar como hipótesis, no como hecho).
- **35.9%** — sin marca identificable.
- **5.8%** del total marcado como falso positivo del detector (carteles,
  herramientas, extintor, fragmentos de estantería).

Marcas encontradas que el catálogo (`data/raw/metadata/skus.csv`) no tenía
identificadas por nombre — solo tenía "Henkel" vs "Competencia
(sin identificar)": **Sika/Sikaflex** (la más frecuente, es competencia),
**Sista, Pattex** (marcas Henkel), **Topex, Afix, Soudal, PegaStic,
Yumbolon, Cesa, Arteplax**.

`claude_labels.csv` es un archivo aparte — no tocó `manifest.csv` ni movió
ningún crop de `pending/`. Alimenta a `src/facings/app/crop_review.py`
(la herramienta Streamlit de revisión humana) como una sugerencia extra
junto a la de FAISS, pero **todavía no está conectado ahí** — falta ese
cableado si se quiere ver ambas sugerencias lado a lado.

## Por qué el techo de confianza está donde está

Los crops de `fotos train/` son chicos en promedio (94×218px) y muchos
están borrosos o tomados de lejos — por eso ~61% no tiene marca legible.
No es un problema del método de lectura, es resolución de origen.

## Próximo paso

**Subir fotos nuevas de mejor calidad** (más cerca, mejor enfoque, buena
luz) antes de seguir clasificando el resto del bucket `unknown` o pasar a
`low_confidence`/`predicted`. Con mejores fotos:

1. El detector (`train_yolo.py`) va a generar crops más grandes y nítidos.
2. La lectura de marca (FAISS y/o revisión visual) va a tener mucho más
   texto legible, subiendo el 38.7% actual.

Flujo para las fotos nuevas: copiarlas a `data/raw/photos/` (o subirlas
vía Supabase si se captura desde la app), correr `normalize_photos.py`,
anotar/generar crops con `crop_detections.py --suggest`, y recién ahí
retomar la revisión (manual o asistida) sobre ese lote nuevo.
