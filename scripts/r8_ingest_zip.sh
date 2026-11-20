#!/usr/bin/env bash
# Bring a new WhatsApp export of field photographs into the round 8 dataset.
#
#   scripts/r8_job.sh ingest_6nov 4G scripts/r8_ingest_zip.sh "data/raw/exportes_whatsapp/fotos 6nov en adelante.zip" 6nov
#
# Extract (validating every CRC, skipping the chat), index, drop copies of anything the
# project already holds, give the survivors stable photo_ names, and run the active
# detector (runs/detection/active_model.json) over them. Earlier photographs keep their names and splits: that is checked,
# and the script stops if anything moved.
#
# Photographs dated after the blind test window go to training (--late-train-from).
# Detection runs on the CPU so it can share the machine with a training run on the GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
ZIP="${1:?uso: r8_ingest_zip.sh <zip> <etiqueta>}"
TAG="${2:?falta la etiqueta, p. ej. 6nov}"
LATE_TRAIN_FROM="${LATE_TRAIN_FROM:-2026-11-07}"
PY=.venv/bin/python
export PYTHONPATH=src
RAW="data/raw/registro_fotografico_${TAG}"
REPORTS=runs/reports
STAMP="$(date +%Y%m%d_%H%M%S)"

echo "=== 1/5 extraer"
$PY -m facings.data.extract_photo_export --zip "$ZIP" --output "$RAW" --report "$REPORTS/extract_${TAG}.csv"

echo "=== 2/5 indexar y unir al indice general"
$PY -m facings.data.index_field_photos --images "$RAW" --output "$REPORTS/field_photo_index_${TAG}.csv" --workers 4
cp "$REPORTS/field_photo_index.csv" "$REPORTS/field_photo_index.before_${STAMP}.csv"
cp "$REPORTS/field_photo_selection.csv" "$REPORTS/field_photo_selection.before_${STAMP}.csv"
$PY - "$REPORTS/field_photo_index.csv" "$REPORTS/field_photo_index_${TAG}.csv" <<'PY'
import sys, pandas as pd
base, new = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])
pd.concat([base[~base["path"].isin(new["path"])], new], ignore_index=True).to_csv(sys.argv[1], index=False)
PY

echo "=== 3/5 deduplicar y asignar splits"
$PY -m facings.data.select_field_photos --late-train-from "$LATE_TRAIN_FROM"
$PY - "$REPORTS/field_photo_selection.before_${STAMP}.csv" "$REPORTS/field_photo_selection.csv" <<'PY'
import sys, pandas as pd
before, after = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])
# Duplicates carry no split; NaN never equals NaN, so blank them before comparing.
merged = before.merge(after, on="path", suffixes=("_antes", "_ahora")).fillna("")
moved = merged[(merged["split_antes"] != merged["split_ahora"]) | (merged["status_antes"] != merged["status_ahora"])]
if len(moved):
    sys.exit(f"{len(moved)} fotos anteriores cambiaron de split o estado: me detengo. Respaldo en {sys.argv[1]}")
print(f"ninguna de las {len(merged)} fotos anteriores cambio de split")
PY

echo "=== 4/5 normalizar las nuevas aceptadas"
LINKS="data/raw/registro_aceptadas_${TAG}"
mkdir -p "$LINKS"
$PY - "$RAW" "$LINKS" <<'PY'
import os, sys, pandas as pd
from pathlib import Path
raw, links = sys.argv[1], Path(sys.argv[2])
s = pd.read_csv("runs/reports/field_photo_selection.csv")
keep = s[s["path"].str.startswith(raw) & (s["status"] == "keep")]
for path in keep["path"]:
    target = links / Path(path).name
    if not target.exists():
        os.symlink(Path(path).resolve(), target)
print(f"{len(keep)} fotos nuevas aceptadas")
PY
$PY -m facings.data.normalize_photos --input "$LINKS" --report "$REPORTS/normalize_registro_${TAG}.csv"
cp "$REPORTS/normalize_registro.csv" "$REPORTS/normalize_registro.before_${STAMP}.csv"
$PY - "$REPORTS/normalize_registro.csv" "$REPORTS/normalize_registro_${TAG}.csv" <<'PY'
import sys, pandas as pd
base, new = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])
new = new[new["status"] == "copied"]
pd.concat([base, new[~new["source_path"].isin(base["source_path"])]], ignore_index=True).to_csv(sys.argv[1], index=False)
print(f"{len(new)} nombres nuevos agregados al mapa de normalizacion")
PY

echo "=== 5/5 detectar en CPU con el detector activo (reanudable)"
ROUND="$($PY -c 'from facings.detection import model_registry as m; print(m.get_active_round("detector"))')"
WEIGHTS="$($PY -c 'from facings.detection import model_registry as m; print(m.get_active_weights("detector"))')"
# Ronda 8 usó detections_round5_clean.parquet; select_crops_to_label lo pide con --detections.
$PY -m facings.detection.dump_detections --weights "$WEIGHTS" \
    --images data/interim/normalized_photos --output "$REPORTS/detections_${ROUND}.parquet" --device cpu --no-half
echo "=== listo"
