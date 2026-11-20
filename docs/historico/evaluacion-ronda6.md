# Ronda 6 — evaluada y RECHAZADA (2026-09-07)

Candidato: `runs/detect/runs/detection/round6_sept/weights/best.pt`
Activo (sin cambios): `round5_clean`

## Qué se hizo

306 fotos (las 270 anteriores + 36 de septiembre, tienda y día distintos a todo
lo previo). Pseudo-etiquetas generadas por round5_clean a imgsz 1920, limpieza de
falsos positivos verificados, 100 épocas de yolo11s a imgsz 1280.

Splits: 214 train / 46 val / 46 test. La limpieza quitó 162 cajas en 70 fotos
(en la ronda 5 fueron 181: menos ahora porque round5_clean ya dejó de detectar
parte de esas regiones — la limpieza anterior se heredó).

## Resultado 1 — mAP sobre el mismo split de validación

|                          |      P |      R |  mAP50 | mAP50-95 |
|--------------------------|--------|--------|--------|----------|
| round5_clean (activo)    | 0.9113 | 0.8309 | 0.8992 |   0.8298 |
| round6_sept (candidato)  | 0.8871 | 0.8356 | 0.8931 |   0.8269 |

Gate: NO promover (delta mAP50-95 −0.0029, umbral +0.01).

Esta métrica está sesgada a favor de round5: las etiquetas de validación son sus
propias pseudo-etiquetas, así que se lo califica en parte por coincidir consigo
mismo. Por eso la decisión no se toma solo con esto.

## Resultado 2 — verdad humana (el criterio que decide)

3142 cajas revisadas a mano en 180 fotos (2962 productos confirmados, 180 falsos
positivos confirmados), localizadas por template matching sobre la foto original.
Punto de operación de la app: imgsz 2560, conf 0.25, TTA.

| Modelo       | FP que dispara |  Productos    | Detecciones |
|--------------|----------------|---------------|-------------|
| round3       | 161/180 (89.4%)| 2909 (98.2%)  | 22 697      |
| round5_clean | 144/180 (80.0%)| 2931 (99.0%)  | 32 654      |
| round6_sept  | 148/180 (82.2%)| 2928 (98.9%)  | 38 841      |

Round 6 dispara 4 falsos positivos más, conserva 3 productos menos y emite 19%
más cajas. Los dos criterios coinciden: no se promueve.

## Corrección de una medición previa

En la ronda 5 se reportó "128/180 falsos positivos, −29% vs round3". Ese número
salió del script viejo, que emparejaba los crops revisados por índice de caja
(`box_id`) contra la lista de detecciones del modelo activo — un índice que solo
es válido si el modelo activo es el mismo que cortó los crops. Estaba comparando
regiones equivocadas.

Con la geometría exacta, round5 sí mejora sobre round3, pero menos: **−17 falsos
positivos (−10.6%) y +22 productos**, no −29%. La dirección era correcta, la
magnitud estaba inflada unas 3 veces.

El bug está corregido en `clean_pseudo_labels.py`: los crops ahora se localizan
por template matching (correlación mediana 0.984, mínima 0.864 sobre los 180),
sin depender de qué modelo los cortó.

## Barrido de resolución (round5_clean)

| imgsz          | FP que dispara  | Productos    | Detecciones |
|----------------|-----------------|--------------|-------------|
| 1280           | 150/180 (83.3%) | 2946 (99.5%) | 28 602      |
| 1920           | 152/180 (84.4%) | 2942 (99.3%) | 30 612      |
| 2560 (la app)  | 144/180 (80.0%) | 2931 (99.0%) | 32 654      |

La resolución alta no compra falsos positivos, al contrario: 2560 es el mejor
punto de los tres. La configuración actual de la app no se toca.

## Conclusión

El self-training tocó techo. Fotos nuevas etiquetadas por el propio modelo le
confirman lo que ya cree, errores incluidos — 36 fotos frescas de otra tienda no
movieron nada. Lo que sí movió la aguja (ronda 5) fueron los 180 negativos
verificados a mano, y son apenas el 0.36% de las ~50 000 cajas de entrenamiento.

La palanca para bajar el 80% de falsos positivos restante es más revisión humana
(`review-app/`), no más fotos.
