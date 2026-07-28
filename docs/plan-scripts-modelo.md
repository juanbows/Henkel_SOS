# Plan de scripts del modelo Henkel SOS

## 1. Objetivo del documento

Este documento organiza como se van a construir los scripts del proyecto antes de tener la data completa. La idea es dejar definido el contrato de cada pieza: que recibe, que produce, donde guarda resultados y como se conecta con el siguiente paso.

El proyecto se desarrollara localmente en WSL, pero el entrenamiento podra ejecutarse en otra maquina con GPU. Por eso los scripts deben ser reproducibles por configuracion, no por rutas absolutas ni pasos manuales escondidos.

## 2. Principio de arquitectura

El sistema no debe ser un unico script gigante. Se va a separar en cuatro capas:

1. **Data pipeline:** organizar fotos, anotaciones, splits, conversiones y crops.
2. **Detector de facings:** entrenar y ejecutar YOLO para ubicar productos, bandejas y promociones.
3. **Reconocedor de SKU:** entrenar embeddings y clasificar crops contra una galeria.
4. **Metricas retail:** agrupar por estante/fila, contar facings, calcular share-of-shelf y generar salidas revisables.

Cada script debe poder ejecutarse desde terminal, aceptar argumentos claros y escribir artefactos en carpetas versionadas por convencion.

## 3. Convencion de carpetas

```text
data/
  raw/
    photos/                 Fotos originales de gondola
    packshots/              Imagenes limpias por SKU
    metadata/               Catalogo SKU, tiendas, sesiones de captura
  interim/
    cvat_exports/           Exports de CVAT en COCO/YOLO
    normalized_photos/      Copias normalizadas con nombres controlados
    crops/                  Crops intermedios por bounding box
    predictions/            Predicciones sin curar
  processed/
    detection_yolo/         Dataset final para YOLO
    recognition/            Dataset final de crops para embeddings
    gallery/                Galeria validada para FAISS
  splits/
    train.txt
    val.txt
    test.txt

configs/
  data.yaml
  detection_yolo11m.yaml
  recognition_convnext_tiny.yaml
  pipeline_local.yaml
  pipeline_train_machine.yaml

runs/
  detection/
  recognition/
  inference/
  reports/
```

Los datos pesados no se suben a Git. Lo que si debe subirse es la estructura, los configs, scripts y documentacion.

## 4. Metadata minima

Antes de entrenar, conviene definir archivos tabulares simples.

### `data/raw/metadata/skus.csv`

Columnas sugeridas:

```text
sku_id,brand,line,product_name,presentation,barcode,status,notes
```

Ejemplo:

```text
AFIX_SIL_GREEN_280ML,Afix,Silicona,Silicona multiuso verde,280ml,,active,
SISTA_F101_WHITE_300ML,Sista,F101,Sellador blanco,300ml,,active,
```

### `data/raw/metadata/photos.csv`

Columnas sugeridas:

```text
photo_id,file_name,store_id,capture_date,device,section,notes
```

### `data/raw/metadata/annotation_policy.md`

Documento corto con reglas de anotacion:

- Que cuenta como facing.
- Como anotar productos tapados.
- Cuando usar `tray_or_box`.
- Cuando usar `promo_occluder`.
- Como tratar productos desconocidos.

Este archivo evita que cada anotador invente su propio criterio.

## 5. Scripts de data pipeline

### 5.1 `src/facings/data/normalize_photos.py`

**Objetivo:** copiar fotos crudas a una carpeta normalizada, con nombres consistentes y metadata auditables.

**Entrada:**

- `data/raw/photos/`
- `data/raw/metadata/photos.csv`

**Salida:**

- `data/interim/normalized_photos/`
- reporte `runs/reports/normalize_photos_summary.csv`

**Responsabilidades:**

- Validar extensiones permitidas: jpg, jpeg, png, webp.
- Detectar duplicados por hash.
- Opcionalmente corregir orientacion EXIF.
- Crear nombres estables: `photo_000001.jpg`.
- No modificar el archivo original.

**Comando esperado:**

```bash
python -m facings.data.normalize_photos \
  --input data/raw/photos \
  --metadata data/raw/metadata/photos.csv \
  --output data/interim/normalized_photos
```

### 5.2 `src/facings/data/build_splits.py`

**Objetivo:** crear splits reproducibles train/val/test.

**Entrada:**

- `data/interim/normalized_photos/`
- metadata de tienda/sesion si existe.

**Salida:**

- `data/splits/train.txt`
- `data/splits/val.txt`
- `data/splits/test.txt`

**Regla importante:**

El split no debe mezclar fotos casi identicas de la misma gondola entre train y test. Si hay varias fotos de una misma tienda/sesion, se deben agrupar para evitar fuga de informacion.

**Comando esperado:**

```bash
python -m facings.data.build_splits \
  --images data/interim/normalized_photos \
  --metadata data/raw/metadata/photos.csv \
  --test-size 0.15 \
  --val-size 0.15 \
  --seed 42
```

### 5.3 `src/facings/data/convert_cvat_to_yolo.py`

**Objetivo:** convertir exportaciones de CVAT/COCO al formato YOLO esperado por Ultralytics.

**Entrada:**

- `data/interim/cvat_exports/`
- `data/splits/*.txt`
- `configs/data.yaml`

**Salida:**

```text
data/processed/detection_yolo/
  images/train/
  images/val/
  images/test/
  labels/train/
  labels/val/
  labels/test/
```

**Responsabilidades:**

- Validar que cada imagen tenga label o quede marcada como imagen negativa si aplica.
- Mapear nombres de clase al indice definido en `configs/data.yaml`.
- Reportar cajas pequenas, cajas fuera de rango y clases desconocidas.
- Guardar reporte de conversion.

**Comando esperado:**

```bash
python -m facings.data.convert_cvat_to_yolo \
  --cvat-export data/interim/cvat_exports/export_coco.json \
  --splits data/splits \
  --output data/processed/detection_yolo \
  --data-config configs/data.yaml
```

### 5.4 `src/facings/data/validate_detection_dataset.py`

**Objetivo:** revisar calidad del dataset YOLO antes de entrenar.

**Entrada:**

- `data/processed/detection_yolo/`

**Salida:**

- `runs/reports/detection_dataset_report.md`
- imagenes de muestra con boxes dibujadas.

**Chequeos:**

- Numero de imagenes por split.
- Numero de cajas por clase.
- Distribucion de tamanos de cajas.
- Imagenes sin labels.
- Labels fuera de rango.
- Clases extremadamente desbalanceadas.

**Comando esperado:**

```bash
python -m facings.data.validate_detection_dataset \
  --dataset data/processed/detection_yolo \
  --output runs/reports/detection_dataset_report.md
```

## 6. Scripts del detector

### 6.1 `src/facings/detection/train_yolo.py`

**Objetivo:** entrenar el detector de facings con Ultralytics.

**Entrada:**

- `configs/detection_yolo11m.yaml`
- `configs/data.yaml`
- dataset en `data/processed/detection_yolo/`

**Salida:**

- pesos en `runs/detection/.../weights/best.pt`
- metricas de entrenamiento de Ultralytics.

**Comando esperado local:**

```bash
python -m facings.detection.train_yolo \
  --config configs/detection_yolo11m.yaml
```

**Ajuste para maquina de entrenamiento:**

El mismo script debe aceptar overrides:

```bash
python -m facings.detection.train_yolo \
  --config configs/detection_yolo11m.yaml \
  --device 0 \
  --batch 8 \
  --imgsz 1280
```

### 6.2 `src/facings/detection/predict_yolo.py`

**Objetivo:** ejecutar inferencia sobre fotos nuevas.

**Entrada:**

- pesos `best.pt`
- carpeta o imagen de entrada.

**Salida:**

- predicciones visuales.
- JSON/CSV con boxes, clases y confianza.

**Comando esperado:**

```bash
python -m facings.detection.predict_yolo \
  --weights runs/detection/yolo11m_facings_1280/weights/best.pt \
  --source data/raw/photos \
  --output runs/inference/detection
```

### 6.3 `src/facings/detection/export_onnx.py`

**Objetivo:** exportar el detector para despliegue o inferencia portable.

**Entrada:**

- pesos `.pt`

**Salida:**

- modelo `.onnx`

**Comando esperado:**

```bash
python -m facings.detection.export_onnx \
  --weights runs/detection/yolo11m_facings_1280/weights/best.pt \
  --output runs/detection/yolo11m_facings_1280/model.onnx
```

## 7. Scripts para crops y reconocimiento SKU

### 7.1 `src/facings/data/crop_detections.py`

**Objetivo:** crear crops de facings para entrenar o inferir SKU.

Hay dos modos:

- `from_annotations`: crops desde labels humanos.
- `from_predictions`: crops desde predicciones del detector.

**Entrada:**

- imagenes originales.
- labels YOLO o predicciones JSON.
- catalogo SKU si ya existe anotacion fina.

**Salida:**

```text
data/interim/crops/
  train/
  val/
  test/
```

**Comando esperado:**

```bash
python -m facings.data.crop_detections \
  --mode from_annotations \
  --images data/processed/detection_yolo/images \
  --labels data/processed/detection_yolo/labels \
  --output data/interim/crops
```

### 7.2 `src/facings/data/build_gallery.py`

**Objetivo:** construir la galeria de referencia por SKU.

**Entrada:**

- packshots en `data/raw/packshots/`
- crops reales validados.
- `data/raw/metadata/skus.csv`

**Salida:**

```text
data/processed/gallery/
  images/
  gallery.csv
```

**Regla:**

La galeria debe contener referencias confiables. Es preferible poca galeria buena que muchas imagenes dudosas.

**Comando esperado:**

```bash
python -m facings.data.build_gallery \
  --packshots data/raw/packshots \
  --validated-crops data/interim/crops/validated \
  --skus data/raw/metadata/skus.csv \
  --output data/processed/gallery
```

### 7.3 `src/facings/recognition/train_embeddings.py`

**Objetivo:** entrenar el modelo de embeddings para SKU.

**Entrada:**

- `configs/recognition_convnext_tiny.yaml`
- crops organizados por SKU.

**Salida:**

- pesos del backbone.
- metricas Top-1/Top-3.
- matriz de confusion por SKU/marca.

**Comando esperado:**

```bash
python -m facings.recognition.train_embeddings \
  --config configs/recognition_convnext_tiny.yaml
```

### 7.4 `src/facings/recognition/index_faiss.py`

**Objetivo:** crear indice FAISS de la galeria.

**Entrada:**

- modelo de embeddings.
- `data/processed/gallery/gallery.csv`

**Salida:**

- `data/processed/gallery/faiss.index`
- `data/processed/gallery/embeddings.parquet`

**Comando esperado:**

```bash
python -m facings.recognition.index_faiss \
  --weights runs/recognition/convnext_tiny_sku_embeddings/best.pt \
  --gallery data/processed/gallery/gallery.csv \
  --output data/processed/gallery
```

### 7.5 `src/facings/recognition/classify_crop.py`

**Objetivo:** clasificar crops usando embeddings + FAISS.

**Entrada:**

- crops.
- modelo de embeddings.
- indice FAISS.

**Salida:**

- CSV/JSON con Top-1, Top-3 y score.

**Comando esperado:**

```bash
python -m facings.recognition.classify_crop \
  --crops data/interim/crops/inference \
  --weights runs/recognition/convnext_tiny_sku_embeddings/best.pt \
  --index data/processed/gallery/faiss.index \
  --output runs/inference/sku_predictions.csv
```

## 8. Scripts de metricas retail

### 8.1 `src/facings/shelves/shelf_rows.py`

**Objetivo:** agrupar detecciones por fila de estante.

**Entrada:**

- predicciones del detector.

**Salida:**

- detecciones enriquecidas con `row_id`.

**Estrategia inicial:**

- Clustering por coordenada Y del centro de cada box.
- Reglas de tolerancia segun altura de imagen.
- Mas adelante, deteccion explicita de bordes de estante.

### 8.2 `src/facings/shelves/facing_counts.py`

**Objetivo:** calcular conteos por SKU, marca, fila y foto.

**Entrada:**

- detecciones.
- predicciones SKU.
- metadata SKU.

**Salida:**

- `runs/reports/facing_counts.csv`
- `runs/reports/share_of_shelf.csv`

**Metricas iniciales:**

- facings por SKU.
- facings por marca.
- share-of-shelf por conteo.
- share-of-shelf por area visible.
- conteos inciertos por baja confianza.

### 8.3 `src/facings/shelves/planogram_match.py`

**Objetivo:** comparar realograma detectado contra planograma cuando exista.

**Entrada:**

- secuencia detectada por fila.
- planograma esperado.

**Salida:**

- score de cumplimiento.
- productos faltantes.
- productos fuera de posicion.

Este script puede esperar hasta tener planogramas reales. No bloquea el primer modelo.

## 9. Script orquestador

### `src/facings/pipeline.py`

**Objetivo:** correr el flujo completo de inferencia sobre una carpeta de fotos.

**Entrada:**

- pesos del detector.
- pesos del reconocedor.
- indice FAISS.
- carpeta de fotos.

**Salida:**

```text
runs/inference/<run_id>/
  detections.csv
  crops/
  sku_predictions.csv
  facing_counts.csv
  visualizations/
```

**Comando esperado:**

```bash
python -m facings.pipeline \
  --source data/raw/photos \
  --detector runs/detection/yolo11m_facings_1280/weights/best.pt \
  --recognizer runs/recognition/convnext_tiny_sku_embeddings/best.pt \
  --faiss-index data/processed/gallery/faiss.index \
  --output runs/inference/demo_001
```

Este orquestador se implementa despues de que los scripts individuales funcionen.

## 10. Orden recomendado de implementacion

### Antes de que llegue la data

1. Crear `normalize_photos.py`.
2. Completar `build_splits.py`.
3. Completar `validate_detection_dataset.py`.
4. Mejorar `train_yolo.py` para aceptar overrides por CLI.
5. Crear `export_onnx.py`.
6. Crear metadata templates: `skus.csv`, `photos.csv`, `annotation_policy.md`.

### Cuando lleguen las primeras fotos

1. Copiar fotos a `data/raw/photos/`.
2. Registrar metadata basica en `photos.csv`.
3. Normalizar fotos.
4. Crear split inicial.
5. Anotar primer lote en CVAT.
6. Exportar anotaciones.
7. Convertir a YOLO.
8. Validar dataset.
9. Entrenar primer detector.
10. Revisar errores visualmente.

### Cuando haya crops/SKUs

1. Armar `skus.csv`.
2. Crear galeria con packshots.
3. Generar crops desde anotaciones.
4. Entrenar embeddings.
5. Indexar FAISS.
6. Probar Top-1/Top-3.

## 11. Contratos de salida

Para que el pipeline no se rompa, los scripts deben compartir formatos estables.

### `detections.csv`

```text
image_id,image_path,box_id,class_name,confidence,x1,y1,x2,y2,width,height
```

### `sku_predictions.csv`

```text
image_id,box_id,sku_top1,score_top1,sku_top2,score_top2,sku_top3,score_top3,status
```

### `facing_counts.csv`

```text
image_id,store_id,row_id,sku_id,brand,count,uncertain_count
```

### `share_of_shelf.csv`

```text
image_id,store_id,brand,total_facings,share_by_count,total_area,share_by_area
```

## 12. Criterios para no avanzar a ciegas

No se debe entrenar largo si antes no se valida:

- Que las imagenes estan bien orientadas.
- Que las cajas caen dentro de la imagen.
- Que las clases estan mapeadas correctamente.
- Que train/val/test no tienen fotos casi duplicadas.
- Que los productos pequenos no quedan destruidos por resize.
- Que el reporte visual de labels tiene sentido.

El primer objetivo no es tener el mejor modelo. Es tener un flujo que permita iterar: anotar, entrenar, detectar errores, corregir y volver a entrenar.

## 13. Proxima edicion de codigo

La siguiente tanda de codigo deberia implementar en este orden:

1. `normalize_photos.py`
2. `build_splits.py`
3. `validate_detection_dataset.py`
4. mejoras a `train_yolo.py`
5. `export_onnx.py`
6. templates de metadata

Con eso el repositorio queda listo para recibir la data de manana y empezar el primer ciclo real.
