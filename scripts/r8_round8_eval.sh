#!/usr/bin/env bash
# Grade detector round8 on the blind photographs, then train classifier v3. One job at a time.
#
#   scripts/r8_job.sh round8_eval 6G scripts/r8_round8_eval.sh
#
# Every step is resumable: dumps skip photos already in their parquet, labelling skips
# boxes already answered, so running this again after a stop picks up where it was.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
BLIND=data/interim/blind_test
# La época 30, copiada donde ningún entrenamiento la pisa (docs/ronda8.md, sección 5).
BEST=runs/detect/runs/detection/round8_e30/weights/best.pt
V2=runs/recognition/brand_r8_v2
step() { echo; echo "=== $(date '+%F %T') $*"; }

# Production serves at 2560 with TTA. This model trained at 1280 on 1600 px photos, so the
# size it learned at gets a turn too: whichever wins is the one worth serving.
step "detecciones round8 en las fotos ciegas"
$PY -m facings.detection.dump_detections --weights "$BEST" --images "$BLIND/photos" --output "$BLIND/detections_round8_2560.parquet" --imgsz 2560
$PY -m facings.detection.dump_detections --weights "$BEST" --images "$BLIND/photos" --output "$BLIND/detections_round8_1600.parquet" --imgsz 1600

DETS=("$BLIND/detections_round5.parquet" "$BLIND/detections_round8_2560.parquet" "$BLIND/detections_round8_1600.parquet")
NAMES=(round5 round8_2560 round8_1600)

step "cajas que nadie ha etiquetado"
$PY -m facings.pipeline.compare_detectors_blind --labels "$BLIND/labels.csv" --detections "${DETS[@]}" --names "${NAMES[@]}" \
    --write-unlabeled "$BLIND/unlabeled_round8.csv"

step "etiquetarlas con la suscripcion"
if [ -f "$BLIND/unlabeled_round8.csv" ]; then
    $PY -m facings.data.label_with_claude --boxes "$BLIND/unlabeled_round8.csv" --output "$BLIND/labels_round8_extra.csv" --max-sheets 200
fi

step "comparacion con todas las etiquetas"
EXTRA=()
[ -f "$BLIND/labels_round8_extra.csv" ] && EXTRA=("$BLIND/labels_round8_extra.csv")
$PY -m facings.pipeline.compare_detectors_blind --labels "$BLIND/labels.csv" "${EXTRA[@]}" --detections "${DETS[@]}" --names "${NAMES[@]}"

step "sistema completo con el clasificador v2, por detector"
for name in "${NAMES[@]}"; do
    echo "--- $name"
    $PY -m facings.pipeline.evaluate_blind_test --labels "$BLIND/labels_$name.csv" --classifier "$V2" --no-keep-rules \
        --output "runs/reports/blind_det_${name}_v2.json" | grep -vE '^\s*$'
done

step "dataset del clasificador v3"
$PY -m facings.recognition.build_brand_dataset_r8 --output data/processed/recognition_r8_v3 \
    --report runs/reports/build_brand_dataset_r8_v3.csv \
    --labels data/interim/crops/r8_labels.csv --labels data/interim/crops/r8_mined.csv \
    --labels data/interim/crops/r8_api_alta.csv \
    --relabel data/interim/crops/r8_relabel.csv --dev-labels data/interim/crops/r8_dev_labels.csv

step "entrenar el clasificador v3"
$PY -m facings.recognition.train_brand_classifier --config configs/recognition_r8_v3.yaml

step "clasificador v3 en el test ciego (mismas cajas que v2)"
$PY -m facings.pipeline.evaluate_blind_test --classifier runs/recognition/brand_r8_v3 --no-keep-rules \
    --output runs/reports/blind_r8_v3_sin_reglas.json

step "listo"
