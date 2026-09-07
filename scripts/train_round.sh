#!/usr/bin/env bash
# One self-training round of the "producto" detector, end to end.
#
#   scripts/train_round.sh round6 configs/detection_round6.yaml
#
# The active model (runs/detection/active_model.json) pseudo-labels every photo,
# the hand-verified false positives are subtracted from those labels, and a fresh
# model trains on the result. Nothing is promoted here -- run
# facings.detection.evaluate_against_review afterwards and decide on the numbers.
#
# Rounds 1-6 were run as throwaway scripts in a scratchpad, which is why none of
# them could be reproduced later. This is that script, kept.
set -euo pipefail

ROUND="${1:?uso: scripts/train_round.sh <nombre-ronda> <config.yaml>}"
CONFIG="${2:?uso: scripts/train_round.sh <nombre-ronda> <config.yaml>}"
PHOTOS="${PHOTOS:-data/interim/normalized_photos}"
DATA_CONFIG="${DATA_CONFIG:-configs/data_bootstrap_producto.yaml}"
# Pseudo-labeling runs above the training resolution on purpose: 1280 undercounts
# tall, dense multi-shelf photos, and a box the teacher never draws cannot be learned.
PSEUDO_IMGSZ="${PSEUDO_IMGSZ:-1920}"

cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source .venv/bin/activate

echo "=== 1/6 splits agrupados por tienda+fecha ==="
python -m facings.data.build_splits --images "$PHOTOS" --output data/splits

echo "=== 2/6 pseudo-etiquetas con el modelo activo (imgsz $PSEUDO_IMGSZ) ==="
python -m facings.detection.generate_pseudo_labels \
  --images "$PHOTOS" \
  --output "data/interim/annotation_bootstrap/${ROUND}_full" \
  --imgsz "$PSEUDO_IMGSZ"

echo "=== 3/6 armar dataset YOLO ==="
python -m facings.data.assemble_yolo_dataset \
  --source "data/interim/annotation_bootstrap/${ROUND}_full" \
  --source-format yolo_labels \
  --splits data/splits \
  --output data/processed/detection_yolo \
  --data-config "$DATA_CONFIG"

echo "=== 4/6 restar los falsos positivos verificados a mano ==="
python -m facings.data.clean_pseudo_labels

echo "=== 5/6 validar dataset ==="
python -m facings.data.validate_detection_dataset \
  --dataset data/processed/detection_yolo \
  --data-config "$DATA_CONFIG" \
  --output "runs/reports/detection_dataset_report_${ROUND}.md"

echo "=== 6/6 entrenar ==="
python -m facings.detection.train_yolo --config "$CONFIG"

cat <<EOF

=== LISTO ===
Nada se promovió todavía. Para decidir:

  python -m facings.detection.evaluate_against_review \\
    --weights runs/detect/runs/detection/<activo>/weights/best.pt \\
               runs/detect/runs/detection/${ROUND}/weights/best.pt
EOF
